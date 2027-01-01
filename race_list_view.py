from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import html
import re
import time
import numpy as np
import pandas as pd
import streamlit as st
from harville_calculator import (
    build_budget_mode_tickets,
    calculate_horse_place_probs,
)

SHARED_CACHE_TTL_SEC = 600.0
_MAX_SHARED_AI_CACHE = 600
_MAX_SHARED_PRED_CACHE = 800


@st.cache_resource
def _get_shared_bundle_store() -> dict:
    """プロセス内で全セッション共有する出馬表・オッズキャッシュ（スレッドセーフ）"""
    return {}


@st.cache_resource
def _get_shared_ai_raw_store() -> dict:
    """プロセス内で全セッション共有するLightGBM生予測キャッシュ（スライダー変更時の再推論を回避）"""
    return {}


@st.cache_resource
def _get_shared_pred_store() -> dict:
    """プロセス内で全セッション共有するレース一覧カード集計キャッシュ"""
    return {}


def store_shared_bundle(date_str: str, race_id: str, bundle: dict):
    """共有キャッシュへ1レース分のbundleを保存する"""
    if not bundle:
        return
    store = _get_shared_bundle_store()
    store[(str(date_str)[:10], str(race_id))] = (time.time(), bundle)


def classify_foreign_jockey(jockey_name: str) -> str:
    """
    騎手名から外国人騎手区分を判定する。
    ・'resident'   : JRA通年所属の外国人騎手（ルメール・M.デムーロ）
    ・'short_term' : 短期免許等の外国人騎手（マーカンド・ムーア・モレイラ・C.デムーロ・プーシャン等）
    ・''           : 日本人騎手
    """
    s = str(jockey_name or "").strip()
    if not s or s.lower() in ("nan", "none", "unknown", "unknown_j"):
        return ""
    has_kana = bool(re.search(r"[ァ-ヶーｦ-ﾟ]", s))
    has_latin = bool(re.search(r"[A-Za-zＡ-Ｚａ-ｚ]", s))
    if not (has_kana or has_latin):
        return ""
    if "ルメ" in s:
        return "resident"
    if ("デム" in s or "デムー" in s) and not re.search(r"[CＣｃ]", s):
        return "resident"
    return "short_term"


def compute_race_probabilities(
    df_in: pd.DataFrame,
    artifact: dict,
    train_model,
    eff_ai_weight: float,
    place_blend: float = 0.50,
    dampen_foreign_jockey: bool = True,
) -> pd.DataFrame:
    """
    1レース分の出馬表に対し、単勝確率・2着内率・3着内率を一貫ロジックで算出する。
    ・単勝は対数線形（幾何平均）ブレンドで、大穴への異常な勝率・EV膨張を抑制。
    ・3着内率は線形ブレンド＋市場ハービル複勝率ベースのソフト上限により、
      上位馬の80〜90%超インフレと大穴の過大評価を同時に防止。
    ・外国人騎手の人気先行（市場オッズの過熱）を控えめに補正するオプション付き。
    """
    df = df_in.copy()
    n = len(df)
    if n == 0:
        return df

    odds_arr = np.clip(
        pd.to_numeric(df["win_odds"], errors="coerce").fillna(25.0).to_numpy(dtype=float),
        1.1,
        500.0,
    )
    df["win_odds"] = odds_arr

    r0_meta = df.iloc[0]
    hnum_sig = tuple(pd.to_numeric(df["horse_num"], errors="coerce").fillna(0).astype(int).tolist()) if "horse_num" in df.columns else ()
    raw_cache_key = (
        id(artifact),
        str(r0_meta.get("race_id", "")),
        n,
        hnum_sig,
        tuple(np.round(odds_arr, 2).tolist()),
        str(r0_meta.get("track_condition", "")),
        str(r0_meta.get("surface", "")),
    )
    ai_raw_store = _get_shared_ai_raw_store()
    cached_raw = ai_raw_store.get(raw_cache_key)
    if cached_raw is not None:
        ai_pure_prob, cached_ai_pl = cached_raw
    else:
        ai_pure_prob = np.clip(
            np.asarray(train_model.predict_calibrated_win_probs(df, artifact), dtype=float),
            1e-5,
            0.99,
        )
        ai_pure_prob = ai_pure_prob / max(ai_pure_prob.sum(), 1e-9)
        cached_ai_pl = None
        if hasattr(train_model, "predict_calibrated_place_probs"):
            ai_pl_raw = train_model.predict_calibrated_place_probs(df, artifact)
            if ai_pl_raw is not None and len(ai_pl_raw) == n:
                cached_ai_pl = np.asarray(ai_pl_raw, dtype=float)
        if len(ai_raw_store) >= _MAX_SHARED_AI_CACHE:
            ai_raw_store.pop(next(iter(ai_raw_store)), None)
        ai_raw_store[raw_cache_key] = (ai_pure_prob, cached_ai_pl)

    mkt_raw = 0.80 / odds_arr

    fj_place_mult = np.ones(n, dtype=float)
    if dampen_foreign_jockey and "jockey_id" in df.columns:
        mkt_mult = np.ones(n, dtype=float)
        for idx_j, jk in enumerate(df["jockey_id"].astype(str).tolist()):
            cat = classify_foreign_jockey(jk)
            if cat == "short_term":
                mkt_mult[idx_j] = 0.85
                fj_place_mult[idx_j] = 0.94
            elif cat == "resident":
                mkt_mult[idx_j] = 0.92
                fj_place_mult[idx_j] = 0.97
        mkt_raw = mkt_raw * mkt_mult

    mkt_prob = np.clip(mkt_raw / max(mkt_raw.sum(), 1e-9), 1e-5, 0.99)

    # 単勝確率：対数線形ブレンド
    w = float(np.clip(eff_ai_weight, 0.0, 1.0))
    log_p = (w * np.log(ai_pure_prob)) + ((1.0 - w) * np.log(mkt_prob))
    log_p = log_p - float(np.max(log_p))
    blended_prob = np.exp(log_p)
    df["win_prob"] = blended_prob / max(blended_prob.sum(), 1e-9)

    # 市場オッズ由来の理論複勝率（極端な乖離を抑えるソフト上限用）
    tmp_mkt = pd.DataFrame({"_mkt_p": mkt_prob})
    mkt_harv_pl = calculate_horse_place_probs(tmp_mkt, prob_col="_mkt_p")["pred_place_pct"].to_numpy(dtype=float) / 100.0

    # ハービル公式による 1着率・2着内率・3着内率
    df = calculate_horse_place_probs(df, prob_col="win_prob")

    # 3着内モデルとの穏やかな線形ブレンド（比重を eff_ai_weight に連動しインフレ防止）
    if cached_ai_pl is not None and len(cached_ai_pl) == n:
        base_pb = float(np.clip(place_blend, 0.0, 1.0))
        eff_pb = float(np.clip(base_pb * (w / 0.65), 0.18, max(0.18, w * 0.90)))
        ai_pl_arr = np.clip(cached_ai_pl * fj_place_mult, 0.005, 0.90)
        soft_cap = np.clip(mkt_harv_pl * 2.2 + 0.08, 0.05, 0.88)
        ai_pl_arr = np.minimum(ai_pl_arr, soft_cap)
        harv_pl = np.clip(df["pred_place_pct"].to_numpy(dtype=float) / 100.0, 0.005, 0.90)
        merged_pl = (eff_pb * ai_pl_arr) + ((1.0 - eff_pb) * harv_pl)
        target_pl_sum = min(3.0, float(n))
        merged_pl = np.clip(merged_pl * (target_pl_sum / max(merged_pl.sum(), 1e-9)), 0.005, 0.88)
        df["pred_place_pct"] = (merged_pl * 100.0).round(2)

    return df


def evaluate_race_confidence(
    df_sorted: pd.DataFrame,
    raw_title: str = "",
    is_hurdle: bool = False,
    track_condition: str = "良",
    surface: str = "",
) -> dict:
    """
    レース単位の予想信頼度（ランク S・A・B・C）を厳格に算出する。
    ・軸安定度（◎3着内率・◎勝率・◎オッズ）、上位3頭の層、◎と4位の差に加え、
      重/不良馬場・OP/重賞/特別/ハンデ・新馬/障害・多頭数・芝多頭数・大穴混在を減点。
    ・Sは1日2〜4レースの鉄板枠、Aは勝負枠に厳選するハードゲートを設ける。
    """
    if df_sorted is None or df_sorted.empty:
        return {
            "score": 35,
            "grade": "C",
            "short_label": "信頼度 C",
            "label": "信頼度 C（波乱注意）",
            "stars": "★★☆☆☆",
            "badge_cls": "rl-rconf-c",
            "ring_cls": "rl-ring-slate",
            "val_cls": "rl-ring-val",
        }

    n = len(df_sorted)
    place_vals = pd.to_numeric(df_sorted["pred_place_pct"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    win_vals = pd.to_numeric(df_sorted["pred_win_pct"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    odds_vals = (
        pd.to_numeric(df_sorted["win_odds"], errors="coerce").fillna(10.0).to_numpy(dtype=float)
        if "win_odds" in df_sorted.columns
        else np.full(n, 5.0, dtype=float)
    )

    top1_place = float(place_vals[0]) if n >= 1 else 0.0
    top1_win = float(win_vals[0]) if n >= 1 else 0.0
    top1_odds = float(odds_vals[0]) if n >= 1 else 10.0
    top4_place = float(place_vals[3]) if n >= 4 else (float(place_vals[-1]) if n >= 1 else 0.0)
    top3_win_sum = float(np.sum(win_vals[:3]))
    gap_1_4 = max(0.0, top1_place - top4_place)
    max_top23_odds = float(np.max(odds_vals[1:3])) if n >= 2 else 0.0

    axis_pts = np.clip((top1_place - 32.0) / 42.0, 0.0, 1.0) * 44.0
    win_pts = np.clip((top1_win - 10.0) / 32.0, 0.0, 1.0) * 20.0
    top3_pts = np.clip((top3_win_sum - 32.0) / 38.0, 0.0, 1.0) * 18.0
    gap_pts = np.clip(gap_1_4 / 30.0, 0.0, 1.0) * 14.0

    raw_score = 12.0 + axis_pts + win_pts + top3_pts + gap_pts

    # 馬場状態・馬場種別
    cond = str(track_condition or "")
    if not cond and "track_condition" in df_sorted.columns:
        cond = str(df_sorted.iloc[0].get("track_condition", "良") or "")
    surf = str(surface or "")
    if not surf and "surface" in df_sorted.columns:
        surf = str(df_sorted.iloc[0].get("surface", "") or "")
    is_turf = ("芝" in surf) and ("障" not in surf) and (not is_hurdle)

    if "不良" in cond:
        raw_score -= 12.0
    elif "重" in cond:
        raw_score -= 8.0
    elif "稍" in cond:
        raw_score -= 3.0

    # レース種別・クラスによる減点（後半に多い特別・OP・重賞・芝多頭数を厳格評価）
    t = str(raw_title or "").strip()
    is_shinba = ("新馬" in t)
    is_graded = bool(re.search(r"[\(（\[]\s*(?:J\.?\s*)?G\s*[123ⅠⅡⅢI]\s*[\)）\]]", t, re.IGNORECASE))
    is_open = bool(re.search(r"[\(（\[]\s*L\s*[\)）\]]|リステッド|オープン|\(OP\)", t, re.IGNORECASE))
    is_special = bool(re.search(r"(?:特別|ステークス|賞|杯|S)$", t))

    if is_shinba:
        raw_score -= 14.0
    elif is_hurdle or ("障害" in t):
        raw_score -= 10.0
    elif "未勝利" in t:
        raw_score -= 2.0

    if "ハンデ" in t:
        raw_score -= 8.0
    if is_graded:
        raw_score -= 9.0
    elif is_open:
        raw_score -= 8.0
    elif is_special:
        raw_score -= 5.0

    # 頭数・芝多頭数による波乱リスク減点
    if n >= 17:
        raw_score -= 7.0
    elif n >= 15:
        raw_score -= 4.0
    elif n >= 13:
        raw_score -= 2.0

    if is_turf and n >= 15:
        raw_score -= 4.0

    # 本命オッズの混戦度・上位3頭への大穴混在（AIと市場の乖離）減点
    if top1_odds >= 5.0:
        raw_score -= 11.0
    elif top1_odds >= 3.5:
        raw_score -= 7.0
    elif top1_odds >= 2.5:
        raw_score -= 3.0

    if max_top23_odds >= 30.0:
        raw_score -= 10.0
    elif max_top23_odds >= 18.0:
        raw_score -= 5.0

    # 短期外国人騎手が混戦本命（3.0倍超）の場合は人気先行リスクを少し織り込む
    if "jockey_id" in df_sorted.columns and top1_odds >= 3.0:
        if classify_foreign_jockey(str(df_sorted.iloc[0].get("jockey_id", ""))) == "short_term":
            raw_score -= 3.0

    score = int(round(float(np.clip(raw_score, 15.0, 99.0))))

    is_heavy = ("重" in cond) or ("不良" in cond)
    is_s_ok = (
        score >= 82
        and top1_place >= 66.0
        and top1_odds <= 2.2
        and n <= 16
        and (not is_heavy)
        and (not is_shinba)
        and (not is_hurdle)
        and (not is_graded)
        and (not is_open)
        and (not (is_turf and n >= 16))
        and max_top23_odds < 18.0
    )
    is_a_ok = (
        score >= 68
        and top1_place >= 58.0
        and top1_odds <= 3.2
        and ("不良" not in cond)
        and (not is_shinba)
        and (not is_graded)
        and max_top23_odds < 20.0
    )

    if is_s_ok:
        return {
            "score": score,
            "grade": "S",
            "short_label": "信頼度 S",
            "label": "信頼度 S（鉄板級）",
            "stars": "★★★★★",
            "badge_cls": "rl-rconf-s",
            "ring_cls": "rl-ring-red",
            "val_cls": "rl-ring-val rl-ring-val-red",
        }
    if is_a_ok:
        return {
            "score": score,
            "grade": "A",
            "short_label": "信頼度 A",
            "label": "信頼度 A（有力）",
            "stars": "★★★★☆",
            "badge_cls": "rl-rconf-a",
            "ring_cls": "rl-ring-orange",
            "val_cls": "rl-ring-val rl-ring-val-orange",
        }
    if score >= 50:
        return {
            "score": score,
            "grade": "B",
            "short_label": "信頼度 B",
            "label": "信頼度 B（標準）",
            "stars": "★★★☆☆",
            "badge_cls": "rl-rconf-b",
            "ring_cls": "rl-ring-blue",
            "val_cls": "rl-ring-val rl-ring-val-blue",
        }
    return {
        "score": score,
        "grade": "C",
        "short_label": "信頼度 C",
        "label": "信頼度 C（波乱注意）",
        "stars": "★★☆☆☆",
        "badge_cls": "rl-rconf-c",
        "ring_cls": "rl-ring-slate",
        "val_cls": "rl-ring-val",
    }


def _format_jp_date(date_str: str) -> str:
    """YYYY-MM-DD を '2026年12月20日（日）' 形式に整形する"""
    weekdays = ["月", "火", "水", "木", "金", "土", "日"]
    try:
        dt = datetime.strptime(str(date_str)[:10], "%Y-%m-%d")
        return f"{dt.year}年{dt.month}月{dt.day}日（{weekdays[dt.weekday()]}）"
    except Exception:
        return str(date_str)


def _surface_info(surface_raw: str, title_raw: str = "") -> tuple[str, str, str]:
    """(短縮ラベル, フィルタ用カテゴリ, CSSバッジクラス) を返す"""
    s = str(surface_raw or "")
    t = str(title_raw or "")
    if "障" in s or "障害" in t:
        return "障", "障害", "rl-surf-hurdle"
    if "ダ" in s:
        return "ダ", "ダート", "rl-surf-dirt"
    return "芝", "芝", "rl-surf-turf"


def _detect_grade_badge(title_raw: str, is_hurdle: bool = False) -> tuple[str, str]:
    """(カード追加CSSクラス, 小バッジHTML) を返す"""
    t = str(title_raw or "")
    if re.search(r"[\(（\[]\s*J\.?\s*G\s*1\s*[\)）\]]|[\(（\[]\s*G\s*[1ⅠI]\s*[\)）\]]", t, re.IGNORECASE):
        lbl = "J.G1" if is_hurdle else "G1"
        return "rl-card-g1", f'<span class="rl-grade rl-g1">{lbl}</span>'
    if re.search(r"[\(（\[]\s*J\.?\s*G\s*2\s*[\)）\]]|[\(（\[]\s*G\s*[2Ⅱ]\s*[\)）\]]", t, re.IGNORECASE):
        lbl = "J.G2" if is_hurdle else "G2"
        return "rl-card-g2", f'<span class="rl-grade rl-g2">{lbl}</span>'
    if re.search(r"[\(（\[]\s*J\.?\s*G\s*3\s*[\)）\]]|[\(（\[]\s*G\s*[3Ⅲ]\s*[\)）\]]", t, re.IGNORECASE):
        lbl = "J.G3" if is_hurdle else "G3"
        return "rl-card-g3", f'<span class="rl-grade rl-g3">{lbl}</span>'
    if is_hurdle:
        return "rl-card-hurdle", '<span class="rl-grade rl-hurdle">障害</span>'
    if "新馬" in t:
        return "", '<span class="rl-grade rl-shinba">新馬</span>'
    if "未勝利" in t:
        return "", '<span class="rl-grade rl-maiden">未勝利</span>'
    if re.search(r"[\(（\[]\s*L\s*[\)）\]]|リステッド|オープン|\(OP\)", t, re.IGNORECASE):
        return "", '<span class="rl-grade rl-op">OP・L</span>'
    return "", ""


def _inject_race_list_css():
    st.markdown(
        """
<style>
.rl-hero {
    background: linear-gradient(125deg, #16213e 0%, #2d1b4e 48%, #611f54 100%);
    color: #ffffff;
    border-radius: 14px;
    padding: 18px 22px 16px 22px;
    margin-bottom: 10px;
    box-shadow: 0 4px 14px rgba(22, 33, 62, 0.22);
}
.rl-hero-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
}
.rl-hero-title-wrap {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
}
.rl-hero-title {
    font-size: 1.32rem;
    font-weight: 900;
    letter-spacing: 0.03em;
    color: #ffffff;
}
.rl-model-pill {
    background: rgba(255, 255, 255, 0.92);
    color: #1e293b;
    font-size: 0.72rem;
    font-weight: 800;
    padding: 2px 9px;
    border-radius: 999px;
}
.rl-hero-right {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
}
.rl-date-pill {
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.25);
    color: #f8fafc;
    font-size: 0.84rem;
    font-weight: 700;
    padding: 4px 12px;
    border-radius: 8px;
}
.rl-progress-pill {
    background: rgba(16, 185, 129, 0.25);
    border: 1px solid rgba(110, 231, 183, 0.55);
    color: #d1fae5;
    font-size: 0.76rem;
    font-weight: 700;
    padding: 4px 10px;
    border-radius: 999px;
}
.rl-hero-sub {
    font-size: 0.80rem;
    color: #cbd5e1;
    margin-top: 6px;
}

/* 会場ピルボタン帯 */
.rl-venue-zone + div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] > button {
    min-height: 38px !important;
    height: 38px !important;
    border-radius: 8px !important;
    font-weight: 800 !important;
    padding: 4px 10px !important;
}
.rl-venue-zone + div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] > button[kind="primary"] {
    background-color: #192442 !important;
    border: 1.5px solid #192442 !important;
    color: #ffffff !important;
    box-shadow: 0 2px 6px rgba(25, 36, 66, 0.25) !important;
}
.rl-venue-zone + div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] > button[kind="secondary"] {
    background-color: #ffffff !important;
    border: 1.5px solid #cbd5e1 !important;
    color: #334155 !important;
}

/* レース一覧カード */
.rl-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 12px 16px;
    margin-bottom: 8px;
    display: flex;
    align-items: center;
    gap: 14px;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05);
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
}
.rl-card:hover {
    border-color: #94a3b8;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.10);
}
.rl-card-g1 { border-left: 5px solid #eab308; background: linear-gradient(90deg, #fefce8 0%, #ffffff 18%); }
.rl-card-g2 { border-left: 5px solid #be123c; }
.rl-card-g3 { border-left: 5px solid #047857; }
.rl-card-hurdle { border-left: 5px solid #166534; }
.rl-card-unloaded {
    background: #f8fafc;
    border: 1px dashed #cbd5e1;
}

.rl-rnum-box {
    flex: 0 0 58px;
    width: 58px;
    min-height: 62px;
    background: #192442;
    color: #ffffff;
    border-radius: 9px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 4px 2px;
}
.rl-rnum-box-g1 { background: linear-gradient(135deg, #ca8a04 0%, #eab308 100%); color: #1c1917; }
.rl-rnum-box-g2 { background: linear-gradient(135deg, #881337 0%, #be123c 100%); }
.rl-rnum-box-g3 { background: linear-gradient(135deg, #065f46 0%, #047857 100%); }
.rl-rnum-box-muted { background: #64748b; }
.rl-rnum-venue { font-size: 0.64rem; font-weight: 800; opacity: 0.92; line-height: 1.05; margin-bottom: 1px; }
.rl-rnum-big { font-size: 1.42rem; font-weight: 900; line-height: 1.02; }
.rl-rnum-sub { font-size: 0.66rem; font-weight: 700; opacity: 0.90; margin-top: 2px; }

.rl-mid {
    flex: 1 1 auto;
    min-width: 0;
}
.rl-title-line {
    display: flex;
    align-items: center;
    gap: 7px;
    flex-wrap: wrap;
    margin-bottom: 3px;
}
.rl-race-title {
    font-size: 1.02rem;
    font-weight: 800;
    color: #0f172a;
    line-height: 1.25;
}
.rl-grade {
    font-size: 0.66rem;
    font-weight: 900;
    padding: 1px 6px;
    border-radius: 4px;
    letter-spacing: 0.03em;
}
.rl-g1 { background: #1c1917; color: #fde047; }
.rl-g2 { background: #ffe4e6; color: #9f1239; }
.rl-g3 { background: #d1fae5; color: #065f46; }
.rl-hurdle { background: #dcfce7; color: #166534; }
.rl-shinba { background: #ede9fe; color: #5b21b6; }
.rl-maiden { background: #f1f5f9; color: #475569; }
.rl-op { background: #e0f2fe; color: #0369a1; }

/* レース予想信頼度バッジ（常時表示） */
.rl-rconf {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    font-size: 0.72rem;
    font-weight: 900;
    padding: 2px 8px;
    border-radius: 999px;
    letter-spacing: 0.02em;
    white-space: nowrap;
}
.rl-rconf-s {
    background: linear-gradient(135deg, #b91c1c 0%, #dc2626 100%);
    color: #fef08a;
    border: 1px solid #fca5a5;
    box-shadow: 0 1px 4px rgba(220, 38, 38, 0.25);
}
.rl-rconf-a {
    background: #fee2e2;
    color: #b91c1c;
    border: 1px solid #fca5a5;
}
.rl-rconf-b {
    background: #eff6ff;
    color: #1d4ed8;
    border: 1px solid #93c5fd;
}
.rl-rconf-c {
    background: #f1f5f9;
    color: #475569;
    border: 1px solid #cbd5e1;
}

.rl-meta-line {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    font-size: 0.77rem;
    color: #475569;
    margin-bottom: 5px;
}
.rl-time { font-weight: 700; color: #1d4ed8; }
.rl-surf-badge {
    font-size: 0.68rem;
    font-weight: 800;
    padding: 1px 6px;
    border-radius: 4px;
    color: #ffffff;
}
.rl-surf-turf { background: #15803d; }
.rl-surf-dirt { background: #c2410c; }
.rl-surf-hurdle { background: #166534; }
.rl-cond {
    background: #fef3c7;
    color: #92400e;
    font-weight: 700;
    font-size: 0.68rem;
    padding: 1px 6px;
    border-radius: 4px;
}
.rl-w-note {
    background: #f1f5f9;
    color: #334155;
    font-weight: 700;
    font-size: 0.67rem;
    padding: 1px 6px;
    border-radius: 4px;
    border: 1px solid #cbd5e1;
}

.rl-sig-line {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 0.72rem;
    font-weight: 700;
    margin-bottom: 5px;
    flex-wrap: wrap;
}
.rl-sig-ax { color: #dc2626; }
.rl-sig-pl { color: #ea580c; }
.rl-sig-hm { color: #2563eb; }
.rl-sig-ev { color: #9333ea; }

.rl-top3 {
    display: flex;
    flex-direction: column;
    gap: 3px;
}
.rl-h-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    font-size: 0.82rem;
    line-height: 1.25;
}
.rl-h-left {
    display: flex;
    align-items: center;
    gap: 5px;
    min-width: 0;
    overflow: hidden;
}
.rl-h-idx {
    font-size: 0.74rem;
    font-weight: 700;
    color: #64748b;
    width: 14px;
    flex-shrink: 0;
}
.rl-conf {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 18px;
    height: 18px;
    border-radius: 4px;
    font-size: 0.68rem;
    font-weight: 900;
    flex-shrink: 0;
}
.rl-conf-s { background: #dc2626; color: #ffffff; }
.rl-conf-a { background: #fee2e2; color: #b91c1c; border: 1px solid #fca5a5; }
.rl-conf-b { background: #fef3c7; color: #b45309; border: 1px solid #fcd34d; }
.rl-conf-n { background: #f1f5f9; color: #94a3b8; }

.rl-ubadge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 21px;
    height: 21px;
    border-radius: 50%;
    font-size: 0.72rem;
    font-weight: 800;
    flex-shrink: 0;
}
.rl-h-name {
    font-weight: 800;
    color: #0f172a;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.rl-h-stat {
    font-size: 0.73rem;
    color: #64748b;
    font-weight: 600;
    white-space: nowrap;
    flex-shrink: 0;
}
.rl-h-right {
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 0.74rem;
    font-weight: 700;
    white-space: nowrap;
    flex-shrink: 0;
}
.rl-res-hit1 { color: #b91c1c; background: #fee2e2; padding: 1px 6px; border-radius: 4px; font-weight: 800; }
.rl-res-hit2 { color: #b45309; background: #fef3c7; padding: 1px 6px; border-radius: 4px; font-weight: 800; }
.rl-res-hit3 { color: #0369a1; background: #e0f2fe; padding: 1px 6px; border-radius: 4px; font-weight: 800; }
.rl-res-out { color: #64748b; }
.rl-ev-hot { color: #dc2626; font-weight: 800; }
.rl-ev-dim { color: #64748b; font-weight: 600; }

.rl-right {
    flex: 0 0 184px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 6px;
}
.rl-rings {
    display: flex;
    gap: 7px;
}
.rl-ring {
    width: 54px;
    height: 54px;
    border-radius: 50%;
    background: #f8fafc;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
}
.rl-ring-green { border: 3px solid #10b981; }
.rl-ring-orange { border: 3px solid #f59e0b; }
.rl-ring-red { border: 3px solid #ef4444; }
.rl-ring-blue { border: 3px solid #3b82f6; }
.rl-ring-slate { border: 3px solid #94a3b8; }
.rl-ring-val { font-size: 0.94rem; font-weight: 900; line-height: 1.05; color: #0f172a; }
.rl-ring-val-green { color: #047857; }
.rl-ring-val-orange { color: #b45309; }
.rl-ring-val-red { color: #b91c1c; }
.rl-ring-val-blue { color: #1d4ed8; }
.rl-ring-lbl { font-size: 0.56rem; color: #475569; font-weight: 700; margin-top: 1px; }

.rl-status-row {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 5px;
    flex-wrap: wrap;
}
.rl-status-pill {
    font-size: 0.70rem;
    font-weight: 800;
    padding: 2px 9px;
    border-radius: 5px;
    white-space: nowrap;
}
.rl-st-done { background: #1e293b; color: #ffffff; }
.rl-st-hit { background: #047857; color: #ffffff; }
.rl-st-solid { background: #dc2626; color: #ffffff; }
.rl-st-wait { background: #2563eb; color: #ffffff; }
.rl-st-none { background: #e2e8f0; color: #475569; }

/* カード横のアクションボタン調整 */
.rl-card-row-anchor + div[data-testid="stHorizontalBlock"] {
    align-items: center !important;
    margin-bottom: 4px !important;
}
.rl-card-row-anchor + div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] > button {
    border-radius: 9px !important;
    font-weight: 800 !important;
    min-height: 44px !important;
}

@media (max-width: 768px) {
    .rl-card {
        flex-wrap: wrap;
        padding: 10px 12px;
        gap: 10px;
    }
    .rl-rnum-box {
        flex: 0 0 48px;
        width: 48px;
        min-height: 52px;
    }
    .rl-rnum-big { font-size: 1.22rem; }
    .rl-right {
        flex: 1 1 100%;
        flex-direction: row;
        justify-content: space-between;
        border-top: 1px solid #f1f5f9;
        padding-top: 6px;
    }
    .rl-venue-zone + div[data-testid="stHorizontalBlock"] {
        display: grid !important;
        grid-template-columns: repeat(3, 1fr) !important;
        gap: 6px !important;
    }
    .rl-venue-zone + div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
        width: 100% !important;
        min-width: 0 !important;
        flex: unset !important;
    }
}
</style>
""",
        unsafe_allow_html=True,
    )


def _get_bundle_cache(date_str: str) -> dict[str, dict]:
    all_cache = st.session_state.setdefault("rl_bundle_cache", {})
    return all_cache.setdefault(str(date_str)[:10], {})


def _get_failed_set(date_str: str) -> set[str]:
    all_failed = st.session_state.setdefault("rl_failed_rids", {})
    return all_failed.setdefault(str(date_str)[:10], set())


def _parse_start_time_key(start_time: str, race_num: int) -> tuple[int, int]:
    """'13:10' などの発走時刻を並び替え用タプル (分換算, R番号) に変換する"""
    m = re.search(r"(\d{1,2})\s*[:：]\s*(\d{2})", str(start_time or ""))
    if m:
        return int(m.group(1)) * 60 + int(m.group(2)), int(race_num)
    return 9999, int(race_num)


def _compute_race_card_summary(
    race_item: dict,
    bundle: dict,
    artifact: dict,
    train_model,
    base_ai_weight: float,
    auto_adjust_weight: bool,
    get_effective_ai_weight_cb,
    place_blend: float,
    style_mode: str,
    exclude_fav1: bool,
    max_axis_odds: float,
    ev_threshold: float,
    dampen_foreign_jockey: bool = True,
) -> dict:
    """1レース分の出馬表bundleから一覧カード表示用サマリーを高速算出する"""
    df = bundle["shutuba_df"].copy()
    if df.empty:
        return {"loaded": False, "race_item": race_item}

    r0 = df.iloc[0]
    race_id_str = str(race_item["race_id"])
    race_num = int(race_item["race_num"])
    venue = str(r0.get("venue", race_item.get("venue", "")))
    raw_title = (
        str(r0["race_title"]).strip()
        if "race_title" in df.columns and pd.notna(r0["race_title"])
        else str(race_item.get("race_title", "")).strip()
    )
    raw_surf = str(r0.get("surface", "芝"))
    dist_val = int(pd.to_numeric(r0.get("distance", 1600), errors="coerce") or 1600)
    surf_short, surf_cat, surf_cls = _surface_info(raw_surf, raw_title)
    is_hurdle = (surf_cat == "障害")
    title_display = raw_title if raw_title else f"{venue}{race_num}R {surf_short}{dist_val}m"
    full_title = title_display if title_display.startswith(venue) else f"{venue}{race_num}R {title_display}"
    start_time = (
        str(r0["start_time"]).strip()
        if "start_time" in df.columns and pd.notna(r0["start_time"])
        else str(race_item.get("start_time", "")).strip()
    )
    track_cond = str(r0.get("track_condition", "良")).strip() if "track_condition" in df.columns else "良"

    if auto_adjust_weight and get_effective_ai_weight_cb is not None:
        eff_w, w_note = get_effective_ai_weight_cb(base_ai_weight, raw_title, raw_surf, True)
    else:
        eff_w, w_note = float(base_ai_weight), ""

    df = compute_race_probabilities(
        df_in=df,
        artifact=artifact,
        train_model=train_model,
        eff_ai_weight=eff_w,
        place_blend=place_blend,
        dampen_foreign_jockey=dampen_foreign_jockey,
    )
    df["horse_num"] = pd.to_numeric(df["horse_num"], errors="coerce").fillna(0).astype(int)
    df["frame_num"] = pd.to_numeric(df.get("frame_num", 4), errors="coerce").fillna(4).astype(int).clip(1, 8)
    df["single_ev"] = (df["pred_win_pct"] / 100.0) * df["win_odds"]

    empty_df = pd.DataFrame()
    modes = build_budget_mode_tickets(
        horses_df=df,
        pairs_df=empty_df,
        exacta_df=empty_df,
        trio_df=empty_df,
        exclude_fav1=exclude_fav1,
        style_mode=style_mode,
        max_axis_odds=float(max_axis_odds),
    )
    m500 = modes["mode_500"]
    score_map = dict(zip(df["horse_num"], zip(df["pred_place_pct"].astype(float), df["pred_win_pct"].astype(float))))
    col1_ord = [int(h) for h in m500.get("col1", m500.get("axis", []))]
    col2_raw = [int(h) for h in m500.get("col2", []) if int(h) not in col1_ord]
    col2_ord = sorted(col2_raw, key=lambda h: score_map.get(h, (0.0, 0.0)), reverse=True)
    used_12 = set(col1_ord) | set(col2_ord)
    extra_c3_ord = [int(h) for h in m500.get("col3", m500.get("followers", [])) if int(h) not in used_12]
    used = used_12 | set(extra_c3_ord)
    rest_ord = sorted([int(h) for h in df["horse_num"].tolist() if int(h) not in used], key=lambda h: score_map.get(h, (0.0, 0.0)), reverse=True)
    order_map = {h: i for i, h in enumerate(col1_ord + col2_ord + extra_c3_ord + rest_ord)}
    df["_ord"] = df["horse_num"].map(order_map).fillna(999)
    df = df.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)
    df["ai_rank"] = np.arange(1, len(df) + 1)

    has_result = bool(("actual_rank" in df.columns) and df["actual_rank"].notna().any())
    race_conf = evaluate_race_confidence(
        df,
        raw_title=raw_title,
        is_hurdle=is_hurdle,
        track_condition=track_cond,
        surface=raw_surf,
    )

    top3_list = []
    for _, r in df.head(3).iterrows():
        ai_rk = int(r["ai_rank"])
        wp = float(r["pred_win_pct"])
        if ai_rk == 1 and wp >= 22.0:
            conf_lbl, conf_cls = "S", "rl-conf-s"
        elif ai_rk == 1 or (ai_rk == 2 and wp >= 14.0):
            conf_lbl, conf_cls = "A", "rl-conf-a"
        elif ai_rk <= 3 and wp >= 9.0:
            conf_lbl, conf_cls = "B", "rl-conf-b"
        else:
            conf_lbl, conf_cls = "-", "rl-conf-n"

        act_rk = int(r["actual_rank"]) if has_result and pd.notna(r.get("actual_rank")) else None
        top3_list.append({
            "ai_rank": ai_rk,
            "horse_num": int(r["horse_num"]),
            "frame_num": int(r["frame_num"]),
            "horse_name": str(r["horse_name"]),
            "jockey": str(r.get("jockey_id", "")),
            "win_odds": float(r["win_odds"]),
            "win_pct": wp,
            "place_pct": float(r["pred_place_pct"]),
            "ev": float(r["single_ev"]),
            "conf_lbl": conf_lbl,
            "conf_cls": conf_cls,
            "actual_rank": act_rk,
        })

    top1_place = float(df.iloc[0]["pred_place_pct"])
    top1_win = float(df.iloc[0]["pred_win_pct"])
    max_ev = float(df["single_ev"].max())
    ev_hot_cnt = int((df["single_ev"] >= float(ev_threshold)).sum())
    n_horses = len(df)
    top1_act = top3_list[0]["actual_rank"] if top3_list else None

    search_blob = " ".join(
        [
            full_title, raw_title, venue, surf_cat, surf_short,
            f"{dist_val}m", str(dist_val), track_cond,
            race_conf["short_label"], race_conf["grade"],
        ]
        + df["horse_name"].astype(str).tolist()
        + df.get("jockey_id", pd.Series(dtype=str)).astype(str).tolist()
    ).lower()

    card_cls, grade_html = _detect_grade_badge(raw_title, is_hurdle=is_hurdle)

    return {
        "loaded": True,
        "race_item": race_item,
        "race_id": race_id_str,
        "race_num": race_num,
        "venue": venue,
        "full_title": full_title,
        "raw_title": raw_title,
        "start_time": start_time,
        "surf_short": surf_short,
        "surf_cat": surf_cat,
        "surf_cls": surf_cls,
        "dist": dist_val,
        "track_cond": track_cond,
        "n_horses": n_horses,
        "is_hurdle": is_hurdle,
        "card_cls": card_cls,
        "grade_html": grade_html,
        "eff_ai_weight": eff_w,
        "weight_note": w_note,
        "has_result": has_result,
        "race_conf": race_conf,
        "top1_place": top1_place,
        "top1_win": top1_win,
        "top1_actual": top1_act,
        "max_ev": max_ev,
        "ev_hot_cnt": ev_hot_cnt,
        "sig_axis_cnt": int((df["ai_rank"] == 1).sum()),
        "sig_place_cnt": int(df["ai_rank"].isin([2, 3]).sum()),
        "sig_himo_cnt": int(df["ai_rank"].isin([4, 5, 6]).sum()),
        "top3": top3_list,
        "search_blob": search_blob,
    }


def _render_loaded_card_html(rec: dict, ev_threshold: float, show_venue_in_box: bool = False) -> str:
    """読み込み済みレースのHTMLカードを描画する（4スペース以上の先頭インデント禁止）"""
    card_cls = f"rl-card {rec['card_cls']}".strip()
    r_num = int(rec["race_num"])
    rbox_extra = ""
    if "rl-card-g1" in rec["card_cls"]:
        rbox_extra = " rl-rnum-box-g1"
    elif "rl-card-g2" in rec["card_cls"]:
        rbox_extra = " rl-rnum-box-g2"
    elif "rl-card-g3" in rec["card_cls"]:
        rbox_extra = " rl-rnum-box-g3"

    venue_box_html = f'<div class="rl-rnum-venue">{html.escape(rec["venue"])}</div>' if show_venue_in_box else ""

    rc = rec["race_conf"]
    rconf_badge = (
        f'<span class="rl-rconf {rc["badge_cls"]}">'
        f'{html.escape(rc["short_label"])} {rc["stars"]}'
        f'</span>'
    )

    title_esc = html.escape(rec["full_title"])
    time_html = f'<span class="rl-time">🕒 {html.escape(rec["start_time"])}</span>' if rec["start_time"] else ""
    cond_esc = html.escape(rec["track_cond"])
    w_pill = (
        f'<span class="rl-w-note">AI {int(rec["eff_ai_weight"] * 100)}% ({html.escape(rec["weight_note"])})</span>'
        if rec["weight_note"]
        else f'<span class="rl-w-note">AI {int(rec["eff_ai_weight"] * 100)}%</span>'
    )

    ev_line = f'<span class="rl-sig-ev">EV{ev_threshold:.2f}+: {rec["ev_hot_cnt"]}頭</span>' if rec["ev_hot_cnt"] > 0 else ""

    top3_rows = []
    for h in rec["top3"]:
        nm_esc = html.escape(h["horse_name"])
        w_cls = f"waku-{int(np.clip(h['frame_num'], 1, 8))}"
        stat_txt = f"{h['win_pct']:.0f}/{h['place_pct']:.0f}%"
        if rec["has_result"] and h["actual_rank"] is not None:
            ar = int(h["actual_rank"])
            if ar == 1:
                right_html = f'<span class="rl-ev-dim">{h["win_odds"]:.1f}倍</span><span class="rl-res-hit1">🥇 1着</span>'
            elif ar == 2:
                right_html = f'<span class="rl-ev-dim">{h["win_odds"]:.1f}倍</span><span class="rl-res-hit2">🥈 2着</span>'
            elif ar == 3:
                right_html = f'<span class="rl-ev-dim">{h["win_odds"]:.1f}倍</span><span class="rl-res-hit3">🥉 3着</span>'
            else:
                right_html = f'<span class="rl-ev-dim">{h["win_odds"]:.1f}倍</span><span class="rl-res-out">{ar}着</span>'
        else:
            ev_cls = "rl-ev-hot" if h["ev"] >= ev_threshold else "rl-ev-dim"
            right_html = f'<span class="{ev_cls}">{h["win_odds"]:.1f}倍 · EV{h["ev"]:.2f}</span>'

        top3_rows.append(
            f'<div class="rl-h-row">'
            f'<div class="rl-h-left">'
            f'<span class="rl-h-idx">{h["ai_rank"]}.</span>'
            f'<span class="rl-conf {h["conf_cls"]}">{h["conf_lbl"]}</span>'
            f'<span class="rl-ubadge {w_cls}">{h["horse_num"]}</span>'
            f'<span class="rl-h-name">{nm_esc}</span>'
            f'<span class="rl-h-stat">{stat_txt}</span>'
            f'</div>'
            f'<div class="rl-h-right">{right_html}</div>'
            f'</div>'
        )
    top3_html = "".join(top3_rows)

    p1 = rec["top1_place"]
    if p1 >= 60.0:
        r1_cls, r1_vcls = "rl-ring rl-ring-red", "rl-ring-val rl-ring-val-red"
    elif p1 >= 45.0:
        r1_cls, r1_vcls = "rl-ring rl-ring-orange", "rl-ring-val rl-ring-val-orange"
    else:
        r1_cls, r1_vcls = "rl-ring rl-ring-slate", "rl-ring-val"

    mev = rec["max_ev"]
    if mev >= ev_threshold:
        r2_cls, r2_vcls = "rl-ring rl-ring-green", "rl-ring-val rl-ring-val-green"
    elif mev >= 1.0:
        r2_cls, r2_vcls = "rl-ring rl-ring-orange", "rl-ring-val rl-ring-val-orange"
    else:
        r2_cls, r2_vcls = "rl-ring rl-ring-slate", "rl-ring-val"

    status_pills = []
    if rec["has_result"]:
        ta = rec["top1_actual"]
        if ta == 1:
            status_pills.append('<span class="rl-status-pill rl-st-hit">🎯 ◎1着</span>')
        elif ta in (2, 3):
            status_pills.append(f'<span class="rl-status-pill rl-st-hit">🎯 ◎{ta}着</span>')
        else:
            status_pills.append('<span class="rl-status-pill rl-st-done">確定済</span>')
    else:
        status_pills.append(f'<span class="rl-status-pill rl-st-none">{html.escape(rc["label"].split("（")[-1].rstrip("）"))}</span>')
    status_html = "".join(status_pills)

    return (
        f'<div class="{card_cls}">'
        f'<div class="rl-rnum-box{rbox_extra}">'
        f'{venue_box_html}'
        f'<div class="rl-rnum-big">{r_num}</div>'
        f'<div class="rl-rnum-sub">{rec["n_horses"]}頭</div>'
        f'</div>'
        f'<div class="rl-mid">'
        f'<div class="rl-title-line"><span class="rl-race-title">{title_esc}</span>{rec["grade_html"]}{rconf_badge}</div>'
        f'<div class="rl-meta-line">{time_html}<span class="rl-surf-badge {rec["surf_cls"]}">{rec["surf_short"]}</span>'
        f'<span>{rec["dist"]}m</span><span>{rec["n_horses"]}頭</span><span class="rl-cond">{cond_esc}</span>{w_pill}</div>'
        f'<div class="rl-sig-line"><span class="rl-sig-ax">軸{rec["sig_axis_cnt"]}</span>'
        f'<span class="rl-sig-pl">複勝圏{rec["sig_place_cnt"]}</span>'
        f'<span class="rl-sig-hm">紐候補{rec["sig_himo_cnt"]}</span>{ev_line}</div>'
        f'<div class="rl-top3">{top3_html}</div>'
        f'</div>'
        f'<div class="rl-right">'
        f'<div class="rl-rings">'
        f'<div class="rl-ring {rc["ring_cls"]}"><span class="{rc["val_cls"]}">{rc["grade"]}</span><span class="rl-ring-lbl">信頼度</span></div>'
        f'<div class="{r1_cls}"><span class="{r1_vcls}">{p1:.0f}</span><span class="rl-ring-lbl">軸3着内%</span></div>'
        f'<div class="{r2_cls}"><span class="{r2_vcls}">{mev:.2f}</span><span class="rl-ring-lbl">最高EV</span></div>'
        f'</div>'
        f'<div class="rl-status-row">{status_html}</div>'
        f'</div>'
        f'</div>'
    )


def _render_unloaded_card_html(r_item: dict, show_venue_in_box: bool = False) -> str:
    r_num = int(r_item["race_num"])
    venue = str(r_item.get("venue", ""))
    venue_box_html = f'<div class="rl-rnum-venue">{html.escape(venue)}</div>' if show_venue_in_box else ""
    raw_t = str(r_item.get("race_title") or r_item.get("label") or f"{venue}{r_num}R").strip()
    is_h = bool(r_item.get("is_hurdle")) or ("障害" in raw_t)
    card_cls, grade_html = _detect_grade_badge(raw_t, is_hurdle=is_h)
    title_esc = html.escape(raw_t)
    time_s = str(r_item.get("start_time", "")).strip()
    time_html = f'<span class="rl-time">🕒 {html.escape(time_s)}</span>' if time_s else ""
    return (
        f'<div class="rl-card rl-card-unloaded {card_cls}">'
        f'<div class="rl-rnum-box rl-rnum-box-muted">'
        f'{venue_box_html}'
        f'<div class="rl-rnum-big">{r_num}</div>'
        f'<div class="rl-rnum-sub">未取得</div>'
        f'</div>'
        f'<div class="rl-mid">'
        f'<div class="rl-title-line"><span class="rl-race-title">{title_esc}</span>{grade_html}</div>'
        f'<div class="rl-meta-line">{time_html}<span>右の「読込」ボタンまたは「最新オッズ更新」で再取得できます</span></div>'
        f'</div>'
        f'<div class="rl-right">'
        f'<span class="rl-status-pill rl-st-none">未読込</span>'
        f'</div>'
        f'</div>'
    )


def _fetch_race_bundles(
    races_to_fetch: list[dict],
    date_str: str,
    shutuba_scraper,
    bundle_cache: dict[str, dict],
    force: bool = False,
    failed_set: set[str] | None = None,
    label_prefix: str = "全レースの出馬表・オッズを取得中...",
) -> tuple[int, int]:
    """
    指定レース群の出馬表・オッズを共有キャッシュ優先＋4並列で高速取得する。
    """
    date_key = str(date_str)[:10]
    shared_store = _get_shared_bundle_store()
    now_ts = time.time()

    targets = []
    for r in races_to_fetch:
        rid = str(r["race_id"])
        if not force:
            if rid in bundle_cache:
                continue
            cached_entry = shared_store.get((date_key, rid))
            if cached_entry is not None and (now_ts - float(cached_entry[0])) <= SHARED_CACHE_TTL_SEC:
                bundle_cache[rid] = cached_entry[1]
                continue
            if failed_set is not None and rid in failed_set:
                continue
        targets.append(r)

    if not targets:
        return 0, 0

    prog = st.progress(0, text=f"{label_prefix} (0/{len(targets)}R)")
    ok_cnt = 0
    err_cnt = 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {
            ex.submit(shutuba_scraper.fetch_shutuba_and_odds, race_id=r["race_id"], date_str=date_key): str(r["race_id"])
            for r in targets
        }
        for idx, fut in enumerate(as_completed(futs), start=1):
            rid = futs[fut]
            try:
                bundle = fut.result()
                if bundle and isinstance(bundle.get("shutuba_df"), pd.DataFrame) and not bundle["shutuba_df"].empty:
                    bundle_cache[rid] = bundle
                    shared_store[(date_key, rid)] = (time.time(), bundle)
                    if failed_set is not None and rid in failed_set:
                        failed_set.discard(rid)
                    ok_cnt += 1
                else:
                    if failed_set is not None:
                        failed_set.add(rid)
                    err_cnt += 1
            except Exception:
                if failed_set is not None:
                    failed_set.add(rid)
                err_cnt += 1
            prog.progress(idx / len(targets), text=f"{label_prefix} ({idx}/{len(targets)}R)")
    prog.empty()
    return ok_cnt, err_cnt


def render_race_list_tab(
    fetched_list: list[dict],
    date_str: str,
    artifact: dict,
    train_model,
    shutuba_scraper,
    base_ai_weight: float,
    auto_adjust_weight: bool,
    get_effective_ai_weight_cb,
    place_blend: float,
    selected_style_mode: str,
    exclude_fav1: bool,
    max_axis_odds: float,
    ev_threshold: float,
    train_status: dict,
    on_select_race_cb,
    on_fetch_day_cb=None,
    model_mtime: float = 0.0,
    dampen_foreign_jockey: bool = True,
):
    """カード形式のJRAレース一覧ページを描画する（起動時に全レースのオッズと予測を自動取得）"""
    _inject_race_list_css()

    date_jp = _format_jp_date(date_str)
    model_badge = str(train_status.get("badge", "LightGBM")).replace("学習元: ", "")

    if not fetched_list:
        hero_empty = (
            '<div class="rl-hero">'
            '<div class="rl-hero-top">'
            '<div class="rl-hero-title-wrap">'
            '<span class="rl-hero-title">JRA レース一覧</span>'
            f'<span class="rl-model-pill">{html.escape(model_badge)}</span>'
            '</div>'
            f'<div class="rl-hero-right"><span class="rl-date-pill">{html.escape(date_jp)}</span></div>'
            '</div>'
            '<div class="rl-hero-sub">指定日のJRA開催レースが見つかりませんでした。左サイドバーから土日祝の開催日を選択してください。</div>'
            '</div>'
        )
        st.markdown(hero_empty, unsafe_allow_html=True)
        if on_fetch_day_cb is not None:
            if st.button("直近の開催レースを再検索して読み込む", type="primary", key="rl_btn_fetch_day", width="stretch"):
                on_fetch_day_cb()
        return

    bundle_cache = _get_bundle_cache(date_str)
    failed_set = _get_failed_set(date_str)

    # メイン画面で現在表示中のレースがあればゼロコストでキャッシュへ反映
    active_df = st.session_state.get("active_race_df")
    active_rid = st.session_state.get("selected_race_id")
    if isinstance(active_df, pd.DataFrame) and not active_df.empty and active_rid:
        act_date = str(active_df.iloc[0].get("date", date_str))[:10]
        if act_date == str(date_str)[:10] and str(active_rid) not in bundle_cache:
            b_act = {
                "shutuba_df": active_df.copy(),
                "pair_odds_df": st.session_state.get("auto_pair_odds_df"),
                "exacta_odds_df": st.session_state.get("auto_exacta_odds_df"),
                "trio_odds_df": st.session_state.get("auto_trio_odds_df"),
                "has_real_multi": st.session_state.get("odds_status_label") == "全券種実オッズ取得済",
                "has_real_win": st.session_state.get("odds_status_label") in ("全券種実オッズ取得済", "単勝実オッズ取得済"),
            }
            bundle_cache[str(active_rid)] = b_act
            store_shared_bundle(date_str, str(active_rid), b_act)

    # 全会場・全レースのオッズを自動で一括取得（共有キャッシュ済みなら一瞬で完了）
    ok_auto, err_auto = _fetch_race_bundles(
        races_to_fetch=fetched_list,
        date_str=date_str,
        shutuba_scraper=shutuba_scraper,
        bundle_cache=bundle_cache,
        force=False,
        failed_set=failed_set,
        label_prefix=f"{date_jp} 全{len(fetched_list)}レースのオッズ・予測を自動取得中...",
    )
    if err_auto > 0 and ok_auto == 0:
        st.warning("一部レースのオッズ取得に失敗しました。「最新オッズ更新」で再試行できます。")

    # 初回ロード後、メイン画面側の active_race_df が別日付のままなら当日のメイン11Rを同期しておく
    cur_active_date = ""
    if isinstance(active_df, pd.DataFrame) and not active_df.empty:
        cur_active_date = str(active_df.iloc[0].get("date", ""))[:10]
    if cur_active_date != str(date_str)[:10] and bundle_cache:
        loaded_items = [r for r in fetched_list if str(r["race_id"]) in bundle_cache]
        if loaded_items:
            default_item = next((r for r in loaded_items if int(r["race_num"]) == 11), loaded_items[0])
            on_select_race_cb(
                default_item,
                date_str,
                preloaded_bundle=bundle_cache[str(default_item["race_id"])],
                switch_to_main=False,
            )
            active_rid = str(default_item["race_id"])

    def _set_rl_venue_cb(v_name: str):
        st.session_state["rl_selected_venue"] = v_name

    def _trigger_app_rerun():
        try:
            st.rerun(scope="app")
        except TypeError:
            st.rerun()

    @st.fragment
    def _render_race_list_interactive_fragment():
        nonlocal active_rid
        active_rid = st.session_state.get("selected_race_id", active_rid)

        venues_in_day = list(dict.fromkeys(r["venue"] for r in fetched_list))
        venue_tabs = venues_in_day + ["全レース"] if len(venues_in_day) > 1 else venues_in_day
        active_venue = st.session_state.get("rl_selected_venue") or st.session_state.get("selected_venue") or venues_in_day[0]
        if active_venue not in venue_tabs:
            active_venue = venues_in_day[0]
        st.session_state["rl_selected_venue"] = active_venue

        if active_venue == "全レース":
            target_races = list(fetched_list)
        else:
            target_races = sorted(
                [r for r in fetched_list if r["venue"] == active_venue],
                key=lambda x: int(x["race_num"]),
            )

        total_day_loaded = sum(1 for r in fetched_list if str(r["race_id"]) in bundle_cache)
        total_day_cnt = len(fetched_list)
        unloaded_in_view = sum(1 for r in target_races if str(r["race_id"]) not in bundle_cache)

        # ヒーローヘッダー（ネイビー〜パープルグラデーション）
        hero_html = (
            '<div class="rl-hero">'
            '<div class="rl-hero-top">'
            '<div class="rl-hero-title-wrap">'
            '<span class="rl-hero-title">JRA レース一覧</span>'
            f'<span class="rl-model-pill">{html.escape(model_badge)}</span>'
            '</div>'
            '<div class="rl-hero-right">'
            f'<span class="rl-date-pill">{html.escape(date_jp)}</span>'
            f'<span class="rl-progress-pill">全{total_day_loaded}/{total_day_cnt}R オッズ・予測反映済</span>'
            '</div>'
            '</div>'
            '<div class="rl-hero-sub">当日の全レースのオッズとAI予測（信頼度 S/A/B/C）を自動表示中。右の「予想を開く →」から買い目・出馬表へ移動できます。</div>'
            '</div>'
        )
        st.markdown(hero_html, unsafe_allow_html=True)

        # 会場ピル切替 ＋ 最新更新ボタン行（on_clickで二重リロードを解消）
        st.markdown('<div class="rl-venue-zone"></div>', unsafe_allow_html=True)
        btn_weights = [1.0] * len(venue_tabs) + ([1.35] if unloaded_in_view > 0 else []) + [1.35]
        v_cols = st.columns(btn_weights)
        for i_v, v_name in enumerate(venue_tabs):
            with v_cols[i_v]:
                if v_name == "全レース":
                    btn_lbl = f"全レース ({total_day_loaded}/{total_day_cnt})"
                else:
                    v_loaded = sum(1 for r in fetched_list if r["venue"] == v_name and str(r["race_id"]) in bundle_cache)
                    v_total = sum(1 for r in fetched_list if r["venue"] == v_name)
                    btn_lbl = f"{v_name} ({v_loaded}/{v_total})"
                st.button(
                    btn_lbl,
                    key=f"rl_venue_{v_name}",
                    type="primary" if v_name == active_venue else "secondary",
                    width="stretch",
                    on_click=_set_rl_venue_cb,
                    args=(v_name,),
                )

        if unloaded_in_view > 0:
            with v_cols[-2]:
                if st.button(f"未読込({unloaded_in_view}R)を再取得", key=f"rl_retry_{active_venue}", type="primary", width="stretch"):
                    failed_set.clear()
                    ok_n, err_n = _fetch_race_bundles(
                        target_races, date_str, shutuba_scraper, bundle_cache, force=False, failed_set=failed_set,
                        label_prefix="未読込レースを再取得中...",
                    )
                    if ok_n > 0:
                        st.toast(f"{ok_n}レースを読み込みました。", icon="✅")
                    if err_n > 0:
                        st.warning(f"{err_n}レースの取得に失敗しました。")
                    st.rerun()

        with v_cols[-1]:
            refresh_lbl = "全レース最新オッズ更新" if active_venue == "全レース" else f"{active_venue} 最新オッズ更新"
            if st.button(refresh_lbl, key=f"rl_refresh_{active_venue}", width="stretch"):
                failed_set.clear()
                ok_n, err_n = _fetch_race_bundles(
                    target_races, date_str, shutuba_scraper, bundle_cache, force=True, failed_set=failed_set,
                    label_prefix="最新オッズを再取得中...",
                )
                st.session_state["rl_pred_cache"] = {}
                _get_shared_pred_store().clear()
                if ok_n > 0:
                    st.toast(f"{ok_n}レースを最新オッズへ更新しました。", icon="🔄")
                if err_n > 0:
                    st.warning(f"{err_n}レースの再取得に失敗しました。")
                st.rerun()

        # 検索・絞り込みバー
        with st.container(border=True):
            f_c1, f_c2, f_c3, f_c4 = st.columns([2.2, 0.95, 1.2, 1.25])
            with f_c1:
                search_q = st.text_input(
                    "検索・絞り込み",
                    placeholder="馬名・騎手・距離・レース名（例: 新馬 / 1600m / 信頼度 S）",
                    key="rl_search_q",
                    label_visibility="collapsed",
                ).strip().lower()
            with f_c2:
                surf_filter = st.selectbox(
                    "馬場",
                    ["全馬場", "芝", "ダート", "障害"],
                    key="rl_surf_filter",
                    label_visibility="collapsed",
                )
            with f_c3:
                cond_filter = st.selectbox(
                    "状態・種別",
                    ["全レース", "信頼度 S・Aのみ", "確定済のみ", "未確定のみ", "新馬・未勝利除く", "重賞・OPのみ", "EV注目あり"],
                    key="rl_cond_filter",
                    label_visibility="collapsed",
                )
            with f_c4:
                sort_mode = st.selectbox(
                    "並び順",
                    ["発走時刻・R順", "12R → 1R", "レース信頼度が高い順", "軸3着内率が高い順", "最高EVが高い順"],
                    key="rl_sort_mode",
                    label_visibility="collapsed",
                )

        # 予測サマリー生成（共有キャッシュ＋セッションキャッシュの二段構成で超高速描画）
        pred_cache = st.session_state.setdefault("rl_pred_cache", {})
        shared_pred_store = _get_shared_pred_store()
        records = []
        for r_item in target_races:
            rid = str(r_item["race_id"])
            if rid in bundle_cache:
                b = bundle_cache[rid]
                sdf = b["shutuba_df"]
                odds_sig = tuple(np.round(pd.to_numeric(sdf["win_odds"], errors="coerce").fillna(25.0).to_numpy(dtype=float), 1).tolist()) if "win_odds" in sdf.columns else ()
                sig_key = (
                    "v6_smart_axis",
                    bool(dampen_foreign_jockey),
                    str(date_str)[:10],
                    rid,
                    len(sdf),
                    odds_sig,
                    round(float(base_ai_weight), 3),
                    bool(auto_adjust_weight),
                    round(float(place_blend), 3),
                    str(selected_style_mode),
                    bool(exclude_fav1),
                    round(float(max_axis_odds), 1),
                    round(float(ev_threshold), 2),
                    round(float(model_mtime), 1),
                    bool(sdf["actual_rank"].notna().any()) if "actual_rank" in sdf.columns else False,
                )
                rec_val = pred_cache.get(sig_key)
                if rec_val is None:
                    rec_val = shared_pred_store.get(sig_key)
                    if rec_val is not None:
                        pred_cache[sig_key] = rec_val
                if rec_val is None:
                    try:
                        rec_val = _compute_race_card_summary(
                            race_item=r_item,
                            bundle=b,
                            artifact=artifact,
                            train_model=train_model,
                            base_ai_weight=base_ai_weight,
                            auto_adjust_weight=auto_adjust_weight,
                            get_effective_ai_weight_cb=get_effective_ai_weight_cb,
                            place_blend=place_blend,
                            style_mode=selected_style_mode,
                            exclude_fav1=exclude_fav1,
                            max_axis_odds=max_axis_odds,
                            ev_threshold=ev_threshold,
                            dampen_foreign_jockey=dampen_foreign_jockey,
                        )
                    except Exception:
                        rec_val = {"loaded": False, "race_item": r_item}
                    pred_cache[sig_key] = rec_val
                    if len(shared_pred_store) >= _MAX_SHARED_PRED_CACHE:
                        shared_pred_store.pop(next(iter(shared_pred_store)), None)
                    shared_pred_store[sig_key] = rec_val
                records.append(rec_val)
            else:
                records.append({"loaded": False, "race_item": r_item})

        # フィルタ適用
        filtered = []
        for rec in records:
            if not rec["loaded"]:
                if search_q:
                    raw_lbl = str(rec["race_item"].get("label", "")).lower()
                    if search_q not in raw_lbl:
                        continue
                if surf_filter != "全馬場" or cond_filter != "全レース":
                    continue
                filtered.append(rec)
                continue

            if search_q and search_q not in rec["search_blob"]:
                continue
            if surf_filter != "全馬場" and rec["surf_cat"] != surf_filter:
                continue
            if cond_filter == "信頼度 S・Aのみ" and rec["race_conf"]["grade"] not in ("S", "A"):
                continue
            if cond_filter == "確定済のみ" and not rec["has_result"]:
                continue
            if cond_filter == "未確定のみ" and rec["has_result"]:
                continue
            if cond_filter == "新馬・未勝利除く" and (("新馬" in rec["raw_title"]) or ("未勝利" in rec["raw_title"])):
                continue
            if cond_filter == "重賞・OPのみ":
                if not re.search(r"[\(（\[]\s*(?:J\.?\s*)?G\s*[123ⅠⅡⅢI]\s*[\)）\]]|[\(（\[]\s*L\s*[\)）\]]|リステッド|オープン|\(OP\)", rec["raw_title"], re.IGNORECASE):
                    continue
            if cond_filter == "EV注目あり" and rec["ev_hot_cnt"] == 0:
                continue
            filtered.append(rec)

        # 並び替え
        if sort_mode == "12R → 1R":
            filtered.sort(
                key=lambda r: (int(r["race_item"]["race_num"]), _parse_start_time_key(r.get("start_time", ""), int(r["race_item"]["race_num"]))[0]),
                reverse=True,
            )
        elif sort_mode == "レース信頼度が高い順":
            filtered.sort(key=lambda r: (1 if r["loaded"] else 0, int(r.get("race_conf", {}).get("score", -1))), reverse=True)
        elif sort_mode == "軸3着内率が高い順":
            filtered.sort(key=lambda r: (1 if r["loaded"] else 0, float(r.get("top1_place", -1.0))), reverse=True)
        elif sort_mode == "最高EVが高い順":
            filtered.sort(key=lambda r: (1 if r["loaded"] else 0, float(r.get("max_ev", -1.0))), reverse=True)
        else:
            if active_venue == "全レース":
                filtered.sort(key=lambda r: _parse_start_time_key(r.get("start_time", ""), int(r["race_item"]["race_num"])))
            else:
                filtered.sort(key=lambda r: int(r["race_item"]["race_num"]))

        if not filtered:
            st.info("条件に一致するレースがありません。絞り込み条件をリセットしてください。")
            return

        # 結果サマリー（確定済みレースが1つ以上ある場合）
        done_recs = [r for r in records if r["loaded"] and r["has_result"]]
        if done_recs:
            hit_top1_win = sum(1 for r in done_recs if r["top1_actual"] == 1)
            hit_top1_pl = sum(1 for r in done_recs if r["top1_actual"] in (1, 2, 3))
            sa_done = [r for r in done_recs if r["race_conf"]["grade"] in ("S", "A")]
            sa_txt = ""
            if sa_done:
                sa_pl = sum(1 for r in sa_done if r["top1_actual"] in (1, 2, 3))
                sa_txt = f" ｜ 信頼度S・A限定 ◎3着内 {sa_pl}/{len(sa_done)}R（{sa_pl/len(sa_done)*100:.0f}%）"
            st.caption(
                f"📊 {active_venue} 確定済み {len(done_recs)}R 速報：◎1着 {hit_top1_win}/{len(done_recs)}R（{hit_top1_win/len(done_recs)*100:.0f}%） / "
                f"◎3着内 {hit_top1_pl}/{len(done_recs)}R（{hit_top1_pl/len(done_recs)*100:.0f}%）{sa_txt}"
            )

        show_venue_box = (active_venue == "全レース")

        # レースカード一覧描画
        for rec in filtered:
            r_item = rec["race_item"]
            rid = str(r_item["race_id"])
            st.markdown('<div class="rl-card-row-anchor"></div>', unsafe_allow_html=True)
            c_card, c_act = st.columns([5.6, 1.15])
            with c_card:
                if rec["loaded"]:
                    st.markdown(_render_loaded_card_html(rec, ev_threshold, show_venue_in_box=show_venue_box), unsafe_allow_html=True)
                else:
                    st.markdown(_render_unloaded_card_html(r_item, show_venue_in_box=show_venue_box), unsafe_allow_html=True)
            with c_act:
                if rec["loaded"]:
                    if st.button("予想を開く →", key=f"rl_open_{rid}", type="primary" if rid == str(active_rid) else "secondary", width="stretch"):
                        on_select_race_cb(r_item, date_str, preloaded_bundle=bundle_cache.get(rid), switch_to_main=True)
                        st.session_state["active_tab"] = "レース予想・買い目"
                        _trigger_app_rerun()
                else:
                    if st.button("読込", key=f"rl_fetch_one_{rid}", width="stretch"):
                        with st.spinner(f"{r_item['venue']} {r_item['race_num']}R を取得中..."):
                            try:
                                bundle = shutuba_scraper.fetch_shutuba_and_odds(race_id=rid, date_str=date_str)
                                bundle_cache[rid] = bundle
                                store_shared_bundle(date_str, rid, bundle)
                                failed_set.discard(rid)
                                st.rerun()
                            except Exception as e:
                                st.error(f"取得エラー: {e}")

    _render_race_list_interactive_fragment()

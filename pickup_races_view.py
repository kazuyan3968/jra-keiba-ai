import html
import time
import numpy as np
import pandas as pd
import streamlit as st
from harville_calculator import (
    build_budget_mode_tickets,
    calculate_exacta_probabilities,
    calculate_horse_place_probs,
    calculate_pair_probabilities,
    calculate_trio_probabilities,
)


def _inject_newspaper_css():
    st.markdown(
        """
        <style>
        .np-header {
            background: #111827; color: #f8fafc; padding: 14px 20px;
            border-top: 4px solid #dc2626; border-bottom: 2px solid #dc2626;
            border-radius: 6px; margin-bottom: 14px;
            display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;
        }
        .np-title { font-size: 1.35rem; font-weight: 900; letter-spacing: 0.08em; }
        .np-sub { font-size: 0.82rem; color: #cbd5e1; }

        .np-card {
            background: #fffdf7; border: 1.5px solid #cbd5e1; border-top: 4px solid #1e293b;
            border-radius: 6px; padding: 14px 16px; margin-bottom: 14px;
            box-shadow: 0 2px 6px rgba(15,23,42,0.06);
        }
        .np-card-s { border-top: 4px solid #dc2626; background: #fffafa; }
        .np-card-a { border-top: 4px solid #ea580c; background: #fffdf5; }
        .np-card-b { border-top: 4px solid #2563eb; background: #f8fbff; }
        .np-card-skip { border-top: 4px solid #94a3b8; background: #f8fafc; opacity: 0.9; }

        .np-card-top {
            display: flex; justify-content: space-between; align-items: center;
            border-bottom: 1px dashed #cbd5e1; padding-bottom: 8px; margin-bottom: 10px; flex-wrap: wrap; gap: 8px;
        }
        .np-race-meta { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
        .np-venue-badge {
            background: #192442; color: #ffffff; font-weight: 900; font-size: 0.95rem;
            padding: 3px 10px; border-radius: 4px;
        }
        .np-rname { font-size: 1.1rem; font-weight: 900; color: #0f172a; }
        .np-cond { font-size: 0.82rem; color: #475569; font-weight: 700; }

        .np-rank-s { background: #dc2626; color: #fff; font-weight: 900; padding: 3px 12px; border-radius: 4px; font-size: 0.86rem; }
        .np-rank-a { background: #ea580c; color: #fff; font-weight: 900; padding: 3px 12px; border-radius: 4px; font-size: 0.86rem; }
        .np-rank-b { background: #2563eb; color: #fff; font-weight: 800; padding: 3px 12px; border-radius: 4px; font-size: 0.84rem; }
        .np-rank-skip { background: #64748b; color: #fff; font-weight: 700; padding: 3px 12px; border-radius: 4px; font-size: 0.82rem; }

        .np-marks-grid {
            display: grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
            gap: 8px; margin-bottom: 10px;
        }
        .np-horse-box {
            background: #ffffff; border: 1px solid #e2e8f0; border-radius: 5px;
            padding: 7px 10px; display: flex; align-items: center; gap: 8px;
        }
        .np-mark-sym { font-size: 1.15rem; font-weight: 900; color: #dc2626; min-width: 20px; text-align: center; }
        .np-hnum {
            display: inline-flex; align-items: center; justify-content: center;
            width: 24px; height: 24px; border-radius: 50%; background: #1e293b; color: #fff;
            font-weight: 800; font-size: 0.78rem; flex-shrink: 0;
        }
        .np-hinfo { line-height: 1.25; overflow: hidden; }
        .np-hname { font-weight: 800; font-size: 0.88rem; color: #0f172a; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
        .np-hsub { font-size: 0.73rem; color: #475569; }

        .np-footer {
            display: flex; justify-content: space-between; align-items: center;
            background: #f1f5f9; border-radius: 5px; padding: 7px 12px; font-size: 0.82rem; flex-wrap: wrap; gap: 8px;
        }
        .np-bet-line { font-weight: 800; color: #192442; }
        .np-metrics { color: #334155; font-weight: 700; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _evaluate_single_race(
    race_item: dict,
    date_str: str,
    artifact: dict,
    train_model,
    shutuba_scraper,
    ai_weight: float,
    place_blend: float,
    selected_style_mode: str,
    exclude_fav1: bool,
    max_axis_odds: float,
    ev_threshold: float,
) -> dict | None:
    bundle = shutuba_scraper.fetch_shutuba_and_odds(
        race_id=race_item["race_id"],
        date_str=date_str,
    )
    race_df = bundle["shutuba_df"].copy()
    if race_df.empty or len(race_df) < 4:
        return None

    ai_pure_prob = train_model.predict_calibrated_win_probs(race_df, artifact)
    mkt_raw = 0.80 / np.clip(race_df["win_odds"].to_numpy(dtype=float), 1.1, 500.0)
    mkt_prob = mkt_raw / mkt_raw.sum()
    blended_prob = (ai_weight * ai_pure_prob) + ((1.0 - ai_weight) * mkt_prob)
    race_df["win_prob"] = blended_prob / blended_prob.sum()

    race_df = calculate_horse_place_probs(race_df, prob_col="win_prob")
    if hasattr(train_model, "predict_calibrated_place_probs"):
        ai_place_prob = train_model.predict_calibrated_place_probs(race_df, artifact)
        if ai_place_prob is not None and len(ai_place_prob) == len(race_df):
            harv_pl = race_df["pred_place_pct"].to_numpy(dtype=float) / 100.0
            merged_pl = (place_blend * ai_place_prob) + ((1.0 - place_blend) * harv_pl)
            target_pl_sum = min(3.0, float(len(race_df)))
            merged_pl = np.clip(merged_pl * (target_pl_sum / max(merged_pl.sum(), 1e-9)), 0.005, 0.96)
            race_df["pred_place_pct"] = (merged_pl * 100.0).round(2)

    pairs_df = calculate_pair_probabilities(race_df, prob_col="win_prob", pair_odds_df=bundle["pair_odds_df"])
    exacta_df = calculate_exacta_probabilities(race_df, prob_col="win_prob", exacta_odds_df=bundle["exacta_odds_df"])
    trio_df = calculate_trio_probabilities(race_df, prob_col="win_prob", trio_odds_df=bundle["trio_odds_df"])

    budget_modes = build_budget_mode_tickets(
        horses_df=race_df,
        pairs_df=pairs_df,
        exacta_df=exacta_df,
        trio_df=trio_df,
        exclude_fav1=exclude_fav1,
        style_mode=selected_style_mode,
        max_axis_odds=max_axis_odds,
    )

    race_df["単勝期待値(EV)"] = (race_df["pred_win_pct"] / 100.0) * race_df["win_odds"]
    race_df = race_df.sort_values(["pred_place_pct", "pred_win_pct"], ascending=[False, False]).reset_index(drop=True)

    top1 = race_df.iloc[0]
    top2 = race_df.iloc[1]
    p1 = float(top1["pred_place_pct"])
    p2 = float(top2["pred_place_pct"])
    w1 = float(top1["pred_win_pct"])
    gap_12 = p1 - p2
    max_win_ev = float(race_df["単勝期待値(EV)"].max())

    m500 = budget_modes["mode_500"]
    df_500 = m500["tickets_df"]
    trio_hit_sum = float(df_500["三連複的中率(%)"].sum()) if not df_500.empty else 0.0
    trio_max_ev = float(df_500["三連複期待値(EV)"].max()) if not df_500.empty else 0.0

    # 勝負度スコア（軸の強さ ＋ 1位と2位の差 ＋ 期待値妙味）
    score = (
        0.55 * p1
        + 0.70 * max(0.0, gap_12)
        + 12.0 * min(max_win_ev, 2.5)
        + 0.50 * trio_hit_sum
    )

    if (p1 >= 58.0 and (gap_12 >= 6.0 or w1 >= 22.0)) or (p1 >= 52.0 and max_win_ev >= max(ev_threshold, 1.30)):
        tier = "S"
        tier_label = "超勝負 (S)"
        reason = f"◎{top1['horse_name']}の3着内率{p1:.0f}%が抜けており軸信頼度抜群。"
    elif p1 >= 48.0 and (trio_hit_sum >= 14.0 or max_win_ev >= ev_threshold):
        tier = "A"
        tier_label = "勝負 (A)"
        reason = f"軸の安定感と期待値（最高EV {max_win_ev:.2f}）のバランスが良好。"
    elif max_win_ev >= ev_threshold + 0.15 or trio_max_ev >= 1.40:
        tier = "B"
        tier_label = "妙味あり (B)"
        reason = f"混戦気味だが高EV馬（最高EV {max_win_ev:.2f}）が潜み配当妙味あり。"
    else:
        tier = "SKIP"
        tier_label = "混戦・見送り"
        reason = f"上位が拮抗（◎{p1:.0f}% vs ○{p2:.0f}%）しており無理に狙う妙味が薄い。"

    marks = ["◎", "○", "▲", "△", "☆"]
    top5_list = []
    for idx_m, (_, row_m) in enumerate(race_df.head(5).iterrows()):
        top5_list.append({
            "mark": marks[idx_m],
            "horse_num": int(row_m["horse_num"]),
            "horse_name": str(row_m["horse_name"]),
            "odds": float(row_m["win_odds"]),
            "place_pct": float(row_m["pred_place_pct"]),
            "ev": float(row_m["単勝期待値(EV)"]),
        })

    r0 = race_df.iloc[0]
    surf_s = "障" if "障" in str(r0["surface"]) else ("ダ" if "ダ" in str(r0["surface"]) else "芝")
    axis_str = "-".join(f"{int(x):02d}" for x in sorted(m500.get("axis", [])))
    foll_str = ",".join(f"{int(x):02d}" for x in sorted(m500.get("followers", [])))

    return {
        "race_item": race_item,
        "race_id": str(race_item["race_id"]),
        "venue": str(race_item["venue"]),
        "race_num": int(race_item["race_num"]),
        "race_title": str(r0.get("race_title") or race_item.get("race_title") or ""),
        "start_time": str(r0.get("start_time") or ""),
        "course_info": f"{surf_s}{int(r0['distance'])}m・{len(race_df)}頭",
        "tier": tier,
        "tier_label": tier_label,
        "score": round(score, 1),
        "reason": reason,
        "top5": top5_list,
        "max_win_ev": round(max_win_ev, 2),
        "trio_hit_sum": round(trio_hit_sum, 1),
        "bet_summary": f"3連複2頭軸流し: {axis_str} → {foll_str}（5点）",
    }


def render_pickup_races_tab(
    fetched_list: list[dict],
    date_str: str,
    artifact: dict,
    train_model,
    shutuba_scraper,
    ai_weight: float,
    place_blend: float,
    selected_style_mode: str,
    exclude_fav1: bool,
    max_axis_odds: float,
    ev_threshold: float,
    on_select_race_cb,
):
    _inject_newspaper_css()

    header_html = (
        '<div class="np-header">'
        '<div class="np-title">KAZUYAN AI スポーツ新聞 ― 本日の勝負レース一覧</div>'
        f'<div class="np-sub">開催日: {html.escape(date_str)} ／ 軸信頼度＆期待値(EV)で全レースを自動格付け</div>'
        '</div>'
    )
    st.markdown(header_html, unsafe_allow_html=True)

    if not fetched_list:
        st.info("先に左サイドバー（またはメインタブ）から「開催レース一覧を取得」を実行してください。")
        return

    venues = ["全会場"] + list(dict.fromkeys(r["venue"] for r in fetched_list))
    c1, c2, c3 = st.columns([1.2, 1.2, 1.6])
    with c1:
        sel_venue = st.selectbox("スキャン対象の開催場", venues, key="pickup_venue_sel")
    with c2:
        scope_opt = st.selectbox(
            "対象レース範囲",
            ["後半レースのみ（9R〜12R）", "全レース（1R〜12R）", "メインのみ（11R）"],
            index=0,
            key="pickup_scope_sel",
        )
    with c3:
        st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
        run_scan = st.button("勝負レースを一括スキャンする", type="primary", width="stretch")

    target_races = list(fetched_list)
    if sel_venue != "全会場":
        target_races = [r for r in target_races if r["venue"] == sel_venue]
    if scope_opt == "後半レースのみ（9R〜12R）":
        target_races = [r for r in target_races if 9 <= int(r["race_num"]) <= 12]
    elif scope_opt == "メインのみ（11R）":
        target_races = [r for r in target_races if int(r["race_num"]) == 11]

    if run_scan:
        if not target_races:
            st.warning("条件に一致するレースがありません。")
        else:
            results = []
            prog = st.progress(0.0, text=f"0 / {len(target_races)} レースを解析中...")
            for idx_r, r_item in enumerate(target_races, start=1):
                prog.progress(
                    idx_r / len(target_races),
                    text=f"{idx_r} / {len(target_races)} 解析中: {r_item['venue']} {r_item['race_num']}R ...",
                )
                try:
                    res = _evaluate_single_race(
                        race_item=r_item,
                        date_str=date_str,
                        artifact=artifact,
                        train_model=train_model,
                        shutuba_scraper=shutuba_scraper,
                        ai_weight=ai_weight,
                        place_blend=place_blend,
                        selected_style_mode=selected_style_mode,
                        exclude_fav1=exclude_fav1,
                        max_axis_odds=max_axis_odds,
                        ev_threshold=ev_threshold,
                    )
                    if res is not None:
                        results.append(res)
                except Exception:
                    pass
                time.sleep(0.15)
            prog.empty()
            tier_order = {"S": 0, "A": 1, "B": 2, "SKIP": 3}
            results.sort(key=lambda x: (tier_order.get(x["tier"], 9), -x["score"]))
            st.session_state["pickup_scan_results"] = results
            st.session_state["pickup_scan_date"] = date_str

    scan_results = st.session_state.get("pickup_scan_results", [])
    if not scan_results:
        st.caption("※「勝負レースを一括スキャンする」を押すと、対象レースの出馬表とオッズを解析して競馬新聞風の勝負度ランキングを作成します。")
        return

    tier_filter = st.multiselect(
        "表示する勝負度ランク",
        ["S", "A", "B", "SKIP"],
        default=["S", "A", "B", "SKIP"],
        format_func=lambda x: {"S": "超勝負 (S)", "A": "勝負 (A)", "B": "妙味あり (B)", "SKIP": "混戦・見送り"}[x],
    )
    shown = [r for r in scan_results if r["tier"] in tier_filter]

    cnt_s = sum(1 for r in scan_results if r["tier"] == "S")
    cnt_a = sum(1 for r in scan_results if r["tier"] == "A")
    cnt_b = sum(1 for r in scan_results if r["tier"] == "B")
    cnt_skip = sum(1 for r in scan_results if r["tier"] == "SKIP")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("超勝負 (S)", f"{cnt_s} R")
    k2.metric("勝負 (A)", f"{cnt_a} R")
    k3.metric("妙味あり (B)", f"{cnt_b} R")
    k4.metric("混戦・見送り", f"{cnt_skip} R")

    for res in shown:
        t = res["tier"]
        card_cls = f"np-card np-card-{t.lower()}"
        rank_cls = f"np-rank-{t.lower()}"

        marks_html_parts = []
        for h in res["top5"]:
            marks_html_parts.append(
                '<div class="np-horse-box">'
                f'<div class="np-mark-sym">{h["mark"]}</div>'
                f'<div class="np-hnum">{h["horse_num"]}</div>'
                '<div class="np-hinfo">'
                f'<div class="np-hname">{html.escape(h["horse_name"])}</div>'
                f'<div class="np-hsub">{h["odds"]:.1f}倍 / 3着内{h["place_pct"]:.0f}% / EV{h["ev"]:.2f}</div>'
                '</div>'
                '</div>'
            )

        card_html = (
            f'<div class="{card_cls}">'
            '<div class="np-card-top">'
            '<div class="np-race-meta">'
            f'<span class="np-venue-badge">{html.escape(res["venue"])} {res["race_num"]}R</span>'
            f'<span class="np-rname">{html.escape(res["race_title"])}</span>'
            f'<span class="np-cond">{html.escape(res["course_info"])} {html.escape(res["start_time"])}</span>'
            '</div>'
            f'<span class="{rank_cls}">{html.escape(res["tier_label"])}</span>'
            '</div>'
            f'<div style="font-size:0.86rem; color:#334155; margin-bottom:9px; font-weight:600;">{html.escape(res["reason"])}</div>'
            f'<div class="np-marks-grid">{"".join(marks_html_parts)}</div>'
            '<div class="np-footer">'
            f'<span class="np-bet-line">{html.escape(res["bet_summary"])}</span>'
            f'<span class="np-metrics">3連複5点合成的中率: {res["trio_hit_sum"]:.1f}% ／ 最高単勝EV: {res["max_win_ev"]:.2f}</span>'
            '</div>'
            '</div>'
        )
        st.markdown(card_html, unsafe_allow_html=True)

        if st.button(f"{res['venue']} {res['race_num']}R の詳細予想・買い目を開く", key=f"open_pickup_{res['race_id']}"):
            on_select_race_cb(res["race_item"], date_str)
            st.rerun()
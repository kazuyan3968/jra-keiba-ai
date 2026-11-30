import os
import re
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

try:
    import lightgbm as lgb
except Exception:
    lgb = None

CATEGORICAL_COLS = ["venue", "surface", "track_condition"]

# 騎手特徴量を3つ（上限キャップ済）に厳選し、
# 「レースのレベル（格×着順・メンバー平均格との差・昇降級差）」と「馬の実力」を主軸に据えた特徴量セット
FEATURE_COLS = [
    "venue",
    "surface",
    "distance",
    "track_condition",
    "current_grade",
    "is_hurdle_race",
    "is_first_hurdle",
    "hurdle_exp_count",
    "hurdle_prev_avg_rank",
    "flat_to_hurdle",
    "frame_num",
    "horse_num",
    "field_size",
    "frame_ratio",
    "weight_carried",
    "horse_weight",
    "weight_diff",
    "abs_weight_diff",
    "weight_ratio",
    # --- 騎手・厩舎（ブレーキ＆上限キャップ済み） ---
    "jockey_place_rate",
    "jockey_surface_win_rate",
    "jockey_upgrade",
    "trainer_win_rate",
    "trainer_place_rate",
    # --- 近走実績（NaN欠損保持） ---
    "past_runs_count",
    "prev1_rank",
    "prev2_rank",
    "prev3_rank",
    "avg_prev_rank",
    "best_prev_rank",
    "rank_trend",
    "rel_prev_rank",
    "prev1_time_diff",
    "rel_time_diff",
    # --- レースレベル・格付け・メンバー比較 ---
    "prev1_grade",
    "prev2_grade",
    "prev3_grade",
    "avg_prev_grade",
    "max_prev_grade",
    "grade_diff",
    "max_grade_gap",
    "race_avg_prev_grade",
    "rel_prev_grade",
    "prev1_level_score",
    "avg_level_score",
    "rel_level_score",
]

# 騎手・厩舎の上限キャップ（トップ騎手の一律暴走を抑え、馬自身の力を主役にする）
JOCKEY_WIN_CAP = 0.14
JOCKEY_PLACE_CAP = 0.36
JOCKEY_UPGRADE_CAP = 0.03
TRAINER_WIN_CAP = 0.14
TRAINER_PLACE_CAP = 0.36


class PureLGBMBooster:
    """
    lightgbm パッケージが無い環境（Streamlit Cloud等）でも、
    model_to_string() のテキストから LightGBM の二分木推論を再現する純粋 NumPy エンジン。
    """

    def __init__(self, model_str: str):
        self.trees = []
        self.sigmoid = 1.0
        self._parse_model_str(model_str)

    def _parse_model_str(self, model_str: str):
        lines = model_str.splitlines()
        cur_tree = None
        for raw_line in lines:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("objective="):
                m_sig = re.search(r"sigmoid:([0-9eE.+-]+)", line)
                if m_sig:
                    self.sigmoid = float(m_sig.group(1))
            elif line.startswith("Tree="):
                if cur_tree is not None:
                    self.trees.append(self._finalize_tree(cur_tree))
                cur_tree = {}
            elif line == "end of trees":
                if cur_tree is not None:
                    self.trees.append(self._finalize_tree(cur_tree))
                    cur_tree = None
            elif cur_tree is not None and "=" in line:
                k, v = line.split("=", 1)
                cur_tree[k] = v.strip()

        if cur_tree is not None:
            self.trees.append(self._finalize_tree(cur_tree))

    @staticmethod
    def _finalize_tree(t: dict) -> dict:
        num_leaves = int(t.get("num_leaves", 1))
        leaf_value = np.fromstring(t.get("leaf_value", "0.0"), sep=" ", dtype=np.float64)
        if num_leaves <= 1 or "split_feature" not in t or not t["split_feature"]:
            return {"num_leaves": 1, "leaf_value": leaf_value}

        split_feature = np.fromstring(t["split_feature"], sep=" ", dtype=np.int32)
        threshold = np.fromstring(t["threshold"], sep=" ", dtype=np.float64)
        decision_type = np.fromstring(t["decision_type"], sep=" ", dtype=np.int32)
        left_child = np.fromstring(t["left_child"], sep=" ", dtype=np.int32)
        right_child = np.fromstring(t["right_child"], sep=" ", dtype=np.int32)
        cat_boundaries = (
            np.fromstring(t["cat_boundaries"], sep=" ", dtype=np.int32)
            if "cat_boundaries" in t and t["cat_boundaries"]
            else np.array([], dtype=np.int32)
        )
        cat_threshold = (
            np.fromstring(t["cat_threshold"], sep=" ", dtype=np.uint32)
            if "cat_threshold" in t and t["cat_threshold"]
            else np.array([], dtype=np.uint32)
        )
        return {
            "num_leaves": num_leaves,
            "split_feature": split_feature,
            "threshold": threshold,
            "decision_type": decision_type,
            "left_child": left_child,
            "right_child": right_child,
            "leaf_value": leaf_value,
            "cat_boundaries": cat_boundaries,
            "cat_threshold": cat_threshold,
        }

    def predict(self, X) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            cols_arr = []
            cat_flags = []
            for col in X.columns:
                s = X[col]
                if isinstance(s.dtype, pd.CategoricalDtype):
                    cols_arr.append(s.cat.codes.to_numpy(dtype=np.float64))
                    cat_flags.append(True)
                else:
                    cols_arr.append(pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64))
                    cat_flags.append(False)
            X_mat = np.column_stack(cols_arr) if cols_arr else np.zeros((len(X), 0), dtype=np.float64)
        else:
            X_mat = np.asarray(X, dtype=np.float64)
            cat_flags = [False] * X_mat.shape[1]

        n_samples = X_mat.shape[0]
        raw_scores = np.zeros(n_samples, dtype=np.float64)

        for tree in self.trees:
            if tree["num_leaves"] <= 1:
                raw_scores += float(tree["leaf_value"][0])
                continue

            sf = tree["split_feature"]
            th = tree["threshold"]
            dt = tree["decision_type"]
            lc = tree["left_child"]
            rc = tree["right_child"]
            lv = tree["leaf_value"]
            cb = tree["cat_boundaries"]
            ct = tree["cat_threshold"]

            for i in range(n_samples):
                node = 0
                while node >= 0:
                    f_idx = int(sf[node])
                    val = X_mat[i, f_idx]
                    d_type = int(dt[node])
                    is_cat = (d_type & 1) == 1
                    default_left = (d_type & 2) != 0
                    missing_type = (d_type >> 2) & 3

                    if is_cat or cat_flags[f_idx]:
                        c_code = -1 if np.isnan(val) else int(val)
                        if missing_type == 0 and c_code < 0:
                            c_code = 0
                        is_missing = (c_code < 0) or (missing_type == 1 and c_code == 0)
                        if is_missing:
                            node = int(lc[node]) if default_left else int(rc[node])
                        else:
                            cat_idx = int(round(th[node]))
                            st_i = int(cb[cat_idx])
                            ed_i = int(cb[cat_idx + 1])
                            w_i = c_code >> 5
                            b_i = c_code & 31
                            in_set = (0 <= w_i < (ed_i - st_i)) and ((int(ct[st_i + w_i]) & (1 << b_i)) != 0)
                            node = int(lc[node]) if in_set else int(rc[node])
                    else:
                        if missing_type == 0:
                            v_num = 0.0 if np.isnan(val) else val
                            is_missing = False
                        elif missing_type == 1:
                            is_missing = np.isnan(val) or (val == 0.0)
                            v_num = val
                        else:
                            is_missing = np.isnan(val)
                            v_num = val

                        if is_missing:
                            node = int(lc[node]) if default_left else int(rc[node])
                        else:
                            node = int(lc[node]) if v_num <= th[node] else int(rc[node])

                raw_scores[i] += float(lv[~node])

        return 1.0 / (1.0 + np.exp(-self.sigmoid * raw_scores))


class BoosterBinaryWrapper:
    """
    lightgbm.Booster テキストから predict_proba を提供するラッパー。
    lightgbm が導入済みの環境ではネイティブ Booster を、未導入環境では PureLGBMBooster を自動選択する。
    """

    def __init__(self, booster_str: str):
        self.booster_str = str(booster_str)
        if lgb is not None:
            self._booster = lgb.Booster(model_str=self.booster_str)
        else:
            self._booster = PureLGBMBooster(self.booster_str)

    def predict_proba(self, X) -> np.ndarray:
        p1 = np.asarray(self._booster.predict(X), dtype=float).reshape(-1)
        p1 = np.clip(p1, 1e-7, 1.0 - 1e-7)
        return np.column_stack([1.0 - p1, p1])


def load_model_artifact(path: str = "models/keiba_lgbm.pkl") -> dict:
    """
    保存済みモデルを読み込み、booster_str 形式の場合は自動で BoosterBinaryWrapper を復元する。
    """
    raw_obj = joblib.load(path)
    if not isinstance(raw_obj, dict):
        raise ValueError("モデルファイル形式が不正です。")
    art = dict(raw_obj)
    if "booster_str" in art and art["booster_str"]:
        art["model"] = BoosterBinaryWrapper(art["booster_str"])
    return art


def parse_race_grade_series(title_series: pd.Series, default_val: float = 1.0) -> np.ndarray:
    """
    レース名・クラス名文字列のシリーズからレース格（グレード数値）をベクトル算出する。
    5.0=G1/J.G1, 4.0=G2/J.G2, 3.0=G3/J.G3, 2.0=L/OP, 1.5=3勝, 1.2=2勝, 1.0=1勝, 0.5=新馬/未勝利
    """
    s = title_series.fillna("").astype(str).str.strip()
    out = np.full(len(s), float(default_val), dtype=float)

    g1_pat = (
        r"[\(（\[]\s*J\.?\s*G\s*1\s*[\)）\]]|[\(（\[]\s*G\s*[1ⅠI]\s*[\)）\]]|\bG1\b|"
        r"ジャパンC|ジャパンカップ|有馬記念|日本ダービー|東京優駿|天皇賞|宝塚記念|"
        r"皐月賞|菊花賞|桜花賞|オークス|優駿牝馬|安田記念|マイルCS|スプリンターズS|"
        r"高松宮記念|大阪杯|フェブラリーS|チャンピオンズC|エリザベス女王杯|秋華賞|"
        r"ヴィクトリアマイル|NHKマイル|ホープフルS|阪神JF|朝日杯FS|中山グランドジャンプ|中山大障害"
    )
    g2_pat = r"[\(（\[]\s*J\.?\s*G\s*2\s*[\)）\]]|[\(（\[]\s*G\s*[2Ⅱ]\s*[\)）\]]|\bG2\b"
    g3_pat = r"[\(（\[]\s*J\.?\s*G\s*3\s*[\)）\]]|[\(（\[]\s*G\s*[3Ⅲ]\s*[\)）\]]|\bG3\b"
    op_pat = r"[\(（\[]\s*L\s*[\)）\]]|リステッド|\(OP\)|オープン"

    m_empty = (s == "") | (s == "nan")
    m_maiden = s.str.contains(r"未勝利|新馬", regex=True)
    m_1w = s.str.contains(r"1勝|500万", regex=True)
    m_2w = s.str.contains(r"2勝|1000万", regex=True)
    m_3w = s.str.contains(r"3勝|1600万", regex=True)
    m_special = s.str.contains(r"(?:記念|カップ|ダービー|オークス|ステークス|賞|S)$", regex=True)
    m_op = s.str.contains(op_pat, case=False, regex=True)
    m_g3 = s.str.contains(g3_pat, case=False, regex=True)
    m_g2 = s.str.contains(g2_pat, case=False, regex=True)
    m_g1 = s.str.contains(g1_pat, case=False, regex=True)

    out = np.where(m_maiden, 0.5, out)
    out = np.where(m_1w, 1.0, out)
    out = np.where(m_2w, 1.2, out)
    out = np.where(m_3w, 1.5, out)
    out = np.where(m_special, 2.0, out)
    out = np.where(m_op, 2.0, out)
    out = np.where(m_g3, 3.0, out)
    out = np.where(m_g2, 4.0, out)
    out = np.where(m_g1, 5.0, out)
    out = np.where(m_empty, float(default_val), out)
    return out


def _normalize_surface_series(s: pd.Series) -> pd.Series:
    raw = s.fillna("UNKNOWN").astype(str).str.strip()
    out = pd.Series("UNKNOWN", index=s.index, dtype="object")
    out = out.mask(raw.str.contains("障", regex=False), "障害")
    out = out.mask((out == "UNKNOWN") & raw.str.contains("ダ", regex=False), "ダート")
    out = out.mask((out == "UNKNOWN") & raw.str.contains("芝", regex=False), "芝")
    return out


def normalize_raw_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    historical_races.csv や出馬表DataFrameの列名の揺れ（rank / finish_rank / 着順 / target など）を
    標準列名へ自動統一する。
    """
    data = df.copy()
    alias_groups = {
        "finish_rank": ["finish_rank", "rank", "result_rank", "order_of_finish", "finish_order", "着順"],
        "win_odds": ["win_odds", "odds", "単勝オッズ", "単勝"],
        "horse_num": ["horse_num", "umaban", "馬番"],
        "frame_num": ["frame_num", "wakuban", "枠番", "枠"],
        "weight_carried": ["weight_carried", "kinryo", "斤量"],
        "horse_weight": ["horse_weight", "weight", "馬体重"],
        "weight_diff": ["weight_diff", "増減", "馬体重増減"],
        "jockey_id": ["jockey_id", "jockey", "jockey_name", "騎手"],
        "trainer_id": ["trainer_id", "trainer", "trainer_name", "調教師", "厩舎"],
        "venue": ["venue", "place", "kaisai", "競馬場", "開催"],
        "surface": ["surface", "track_type", "course_type", "コース", "トラック"],
        "distance": ["distance", "dist", "距離"],
        "track_condition": ["track_condition", "condition", "baba", "馬場", "馬場状態"],
        "date": ["date", "race_date", "開催日", "日付"],
        "race_id": ["race_id", "id", "レースID"],
        "race_title": ["race_title", "race_name", "title", "レース名"],
        "horse_name": ["horse_name", "name", "馬名"],
    }

    for std_col, candidates in alias_groups.items():
        if std_col in data.columns:
            continue
        for cand in candidates:
            if cand in data.columns:
                data[std_col] = data[cand]
                break

    if "finish_rank" not in data.columns:
        for bin_col in ("target", "is_win", "win"):
            if bin_col in data.columns:
                b_vals = pd.to_numeric(data[bin_col], errors="coerce").fillna(0)
                data["finish_rank"] = np.where(b_vals == 1, 1, 7)
                break

    return data


def _clean_person_name(s: pd.Series) -> pd.Series:
    cleaned = s.fillna("UNKNOWN").astype(str).str.strip()
    cleaned = cleaned.str.replace(r"^[▲△☆◇★\s]+", "", regex=True)
    cleaned = cleaned.str.replace(r"\s+", "", regex=True)
    cleaned = cleaned.where(cleaned != "", "UNKNOWN")
    return cleaned


def _compute_expanding_bayes_rate(
    df: pd.DataFrame,
    group_cols: list[str],
    target_col: str,
    prior_mean: float,
    prior_weight: float,
    upper_cap: float | None = None,
) -> np.ndarray:
    """
    時系列リークを完全に防ぐため、開催日(date)単位で「前日までの累積実績」のみから
    ベイズ平滑化勝率／複勝率を算出し、上限キャップで過剰評価を抑える。
    """
    day_grp = (
        df.groupby(["date"] + group_cols, as_index=False)
        .agg(_cnt=(target_col, "count"), _sum=(target_col, "sum"))
        .sort_values("date")
    )
    day_grp["_cum_cnt"] = day_grp.groupby(group_cols)["_cnt"].cumsum() - day_grp["_cnt"]
    day_grp["_cum_sum"] = day_grp.groupby(group_cols)["_sum"].cumsum() - day_grp["_sum"]
    day_grp["_rate"] = (day_grp["_cum_sum"] + prior_weight * prior_mean) / (day_grp["_cum_cnt"] + prior_weight)
    merged = df[["date"] + group_cols].merge(
        day_grp[["date"] + group_cols + ["_rate"]],
        on=["date"] + group_cols,
        how="left",
    )
    arr = merged["_rate"].fillna(prior_mean).to_numpy(dtype=float)
    if upper_cap is not None:
        arr = np.minimum(arr, float(upper_cap))
    return arr


def _compute_run_level_score(rank_arr: np.ndarray, grade_arr: np.ndarray) -> np.ndarray:
    """
    「どのレベルのレースで何着だったか」を1つのスコアに統合する。
    例:
      ・G1(5.0)で3着  -> 5.0 * (10 / (3 + 2)) = 10.0
      ・G1(5.0)で5着  -> 5.0 * (10 / (5 + 2)) =  7.14
      ・G3(3.0)で1着  -> 3.0 * (10 / (1 + 2)) = 10.0
      ・1勝(1.0)で1着 -> 1.0 * (10 / (1 + 2)) =  3.33
    ※ 欠損（NaN）はそのままNaNを保持する。
    """
    r = np.asarray(rank_arr, dtype=float)
    g = np.asarray(grade_arr, dtype=float)
    valid = (~np.isnan(r)) & (~np.isnan(g))
    out = np.full(len(r), np.nan, dtype=float)
    r_clip = np.clip(r[valid], 1.0, 18.0)
    g_clip = np.clip(g[valid], 0.5, 5.5)
    out[valid] = g_clip * (10.0 / (r_clip + 2.0))
    return out


def build_entity_stats_artifact(train_df: pd.DataFrame) -> dict:
    """
    学習完了時点の過去データ全体から、推論時に参照する騎手・厩舎・コース相性（芝・ダート・障害）の
    ベイズ平滑化＋上限キャップ済み実績辞書を構築する。
    """
    df = normalize_raw_columns(train_df)
    df["jockey_clean"] = _clean_person_name(df["jockey_id"])
    df["trainer_clean"] = _clean_person_name(df["trainer_id"])
    df["surface_clean"] = _normalize_surface_series(df["surface"]).replace("UNKNOWN", "芝")
    if "race_title" in df.columns:
        df.loc[df["race_title"].fillna("").astype(str).str.contains("障害", regex=False), "surface_clean"] = "障害"

    df["venue_clean"] = df["venue"].fillna("東京").astype(str).str.strip()
    df["is_win"] = (pd.to_numeric(df["finish_rank"], errors="coerce") == 1).astype(float)
    df["is_place"] = (pd.to_numeric(df["finish_rank"], errors="coerce") <= 3).astype(float)

    base_win = float(df["is_win"].mean()) if len(df) > 0 else 0.075
    base_place = float(df["is_place"].mean()) if len(df) > 0 else 0.225

    def _agg_map(cols: list[str], target: str, prior_m: float, prior_w: float, upper_cap: float | None = None) -> dict:
        g = df.groupby(cols).agg(cnt=(target, "count"), s=(target, "sum"))
        rates = (g["s"] + prior_w * prior_m) / (g["cnt"] + prior_w)
        if upper_cap is not None:
            rates = rates.clip(upper=float(upper_cap))
        if len(cols) == 1:
            return {str(k): round(float(v), 5) for k, v in rates.items()}
        return {"|".join(str(x) for x in k): round(float(v), 5) for k, v in rates.items()}

    return {
        "base_win": round(float(base_win), 5),
        "base_place": round(float(base_place), 5),
        "jockey_win": _agg_map(["jockey_clean"], "is_win", base_win, 60.0, JOCKEY_WIN_CAP),
        "jockey_place": _agg_map(["jockey_clean"], "is_place", base_place, 60.0, JOCKEY_PLACE_CAP),
        "jockey_surface_win": _agg_map(["jockey_clean", "surface_clean"], "is_win", base_win, 45.0, JOCKEY_WIN_CAP),
        "jockey_venue_win": _agg_map(["jockey_clean", "venue_clean"], "is_win", base_win, 45.0, JOCKEY_WIN_CAP),
        "trainer_win": _agg_map(["trainer_clean"], "is_win", base_win, 50.0, TRAINER_WIN_CAP),
        "trainer_place": _agg_map(["trainer_clean"], "is_place", base_place, 50.0, TRAINER_PLACE_CAP),
    }


def create_features(
    df: pd.DataFrame,
    category_maps: dict | None = None,
    is_training: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """
    出馬表・過去走データからLightGBM用の特徴量DataFrameとメタ辞書を生成する。
    ・過去走が取得できない場合（海外馬・初出走等）は仮値7着を入れず np.nan のまま保持する。
    ・騎手特徴量は3項目へ整理＋強めのベイズ平滑化＆上限キャップ（勝率14%・複勝率36%・乗り替わり±3%）でブレーキをかける。
    ・レースのレベル評価（格×着順スコア、今回メンバー平均格との差、昇降級差）を主軸特徴量として組み込む。
    """
    data = normalize_raw_columns(df)
    if "race_id" not in data.columns:
        data["race_id"] = "SINGLE_RACE"
    data["race_id"] = data["race_id"].astype(str)
    if "date" not in data.columns:
        data["date"] = "2026-01-01"
    data["date"] = data["date"].astype(str)

    num_defaults = {
        "distance": 1800.0,
        "frame_num": 4.0,
        "horse_num": 8.0,
        "weight_carried": 56.0,
        "horse_weight": 476.0,
        "weight_diff": 0.0,
    }
    for col, default_val in num_defaults.items():
        if col not in data.columns:
            data[col] = default_val
        data[col] = pd.to_numeric(data[col], errors="coerce").fillna(default_val)

    for p_col in ("prev1_rank", "prev2_rank", "prev3_rank", "prev1_time_diff", "prev1_grade", "prev2_grade", "prev3_grade"):
        if p_col not in data.columns:
            data[p_col] = np.nan
        data[p_col] = pd.to_numeric(data[p_col], errors="coerce")

    for col in CATEGORICAL_COLS:
        if col not in data.columns:
            data[col] = "UNKNOWN"
        data[col] = data[col].fillna("UNKNOWN").astype(str).str.strip()
        data.loc[data[col] == "", col] = "UNKNOWN"

    # トラック種別（芝 / ダート / 障害）の正規化
    data["surface"] = _normalize_surface_series(data["surface"])
    if "race_title" in data.columns:
        is_title_hurdle = data["race_title"].fillna("").astype(str).str.contains("障害", regex=False)
        data.loc[is_title_hurdle, "surface"] = "障害"

    for ps_col in ("prev1_surface", "prev2_surface", "prev3_surface"):
        if ps_col in data.columns:
            data[ps_col] = _normalize_surface_series(data[ps_col])
        else:
            data[ps_col] = "UNKNOWN"

    if "current_grade" in data.columns and pd.to_numeric(data["current_grade"], errors="coerce").notna().any():
        data["current_grade"] = pd.to_numeric(data["current_grade"], errors="coerce").fillna(1.0)
    elif "race_title" in data.columns:
        data["current_grade"] = parse_race_grade_series(data["race_title"], default_val=1.0)
    else:
        data["current_grade"] = 1.0

    # 障害レース判定
    is_hurdle = (data["surface"] == "障害").to_numpy(dtype=bool)
    data["is_hurdle_race"] = is_hurdle.astype(float)

    # 学習時（historical_races.csv）の過去グレード・過去着順・過去障害経験数の復元
    if is_training and "horse_name" in data.columns:
        tmp_h = data[["date", "race_id", "horse_name", "current_grade", "surface"]].copy()
        tmp_h["_h_norm"] = tmp_h["horse_name"].fillna("").astype(str).str.replace(r"\s+", "", regex=True)
        tmp_h["_rank_num"] = pd.to_numeric(data["finish_rank"], errors="coerce") if "finish_rank" in data.columns else np.nan
        tmp_h["_is_h"] = (tmp_h["surface"] == "障害").astype(float)
        tmp_h = tmp_h.sort_values(["_h_norm", "date", "race_id"])

        valid_h = tmp_h["_h_norm"] != ""
        g1_shift = tmp_h.groupby("_h_norm")["current_grade"].shift(1).where(valid_h, np.nan)
        g2_shift = tmp_h.groupby("_h_norm")["current_grade"].shift(2).where(valid_h, np.nan)
        g3_shift = tmp_h.groupby("_h_norm")["current_grade"].shift(3).where(valid_h, np.nan)
        data.loc[tmp_h.index, "prev1_grade"] = data.loc[tmp_h.index, "prev1_grade"].fillna(g1_shift)
        data.loc[tmp_h.index, "prev2_grade"] = data.loc[tmp_h.index, "prev2_grade"].fillna(g2_shift)
        data.loc[tmp_h.index, "prev3_grade"] = data.loc[tmp_h.index, "prev3_grade"].fillna(g3_shift)

        r1_shift = tmp_h.groupby("_h_norm")["_rank_num"].shift(1).where(valid_h, np.nan)
        r2_shift = tmp_h.groupby("_h_norm")["_rank_num"].shift(2).where(valid_h, np.nan)
        r3_shift = tmp_h.groupby("_h_norm")["_rank_num"].shift(3).where(valid_h, np.nan)
        data.loc[tmp_h.index, "prev1_rank"] = data.loc[tmp_h.index, "prev1_rank"].fillna(r1_shift)
        data.loc[tmp_h.index, "prev2_rank"] = data.loc[tmp_h.index, "prev2_rank"].fillna(r2_shift)
        data.loc[tmp_h.index, "prev3_rank"] = data.loc[tmp_h.index, "prev3_rank"].fillna(r3_shift)

        s1_shift = tmp_h.groupby("_h_norm")["surface"].shift(1).fillna("UNKNOWN").where(valid_h, "UNKNOWN")
        s2_shift = tmp_h.groupby("_h_norm")["surface"].shift(2).fillna("UNKNOWN").where(valid_h, "UNKNOWN")
        s3_shift = tmp_h.groupby("_h_norm")["surface"].shift(3).fillna("UNKNOWN").where(valid_h, "UNKNOWN")
        data.loc[tmp_h.index, "prev1_surface"] = np.where(data.loc[tmp_h.index, "prev1_surface"] == "UNKNOWN", s1_shift, data.loc[tmp_h.index, "prev1_surface"])
        data.loc[tmp_h.index, "prev2_surface"] = np.where(data.loc[tmp_h.index, "prev2_surface"] == "UNKNOWN", s2_shift, data.loc[tmp_h.index, "prev2_surface"])
        data.loc[tmp_h.index, "prev3_surface"] = np.where(data.loc[tmp_h.index, "prev3_surface"] == "UNKNOWN", s3_shift, data.loc[tmp_h.index, "prev3_surface"])

        cum_hurdle = (tmp_h.groupby("_h_norm")["_is_h"].cumsum() - tmp_h["_is_h"]).where(valid_h, 0.0)
        data.loc[tmp_h.index, "hurdle_exp_count"] = cum_hurdle.to_numpy(dtype=float)
    else:
        if "past_hurdle_runs5" in data.columns and pd.to_numeric(data["past_hurdle_runs5"], errors="coerce").notna().any():
            data["hurdle_exp_count"] = pd.to_numeric(data["past_hurdle_runs5"], errors="coerce").fillna(0.0)
        else:
            h_cnt = (
                (data["prev1_surface"] == "障害").astype(float)
                + (data["prev2_surface"] == "障害").astype(float)
                + (data["prev3_surface"] == "障害").astype(float)
            )
            data["hurdle_exp_count"] = h_cnt

    valid_p5 = pd.to_numeric(data["valid_past_runs5"], errors="coerce").fillna(3.0) if "valid_past_runs5" in data.columns else 3.0
    has_past_info = (
        (valid_p5 > 0)
        | data["prev1_rank"].notna()
        | (data["prev1_surface"] != "UNKNOWN")
    )
    data["is_first_hurdle"] = (is_hurdle & (data["hurdle_exp_count"] == 0) & has_past_info).astype(float)
    data["flat_to_hurdle"] = (is_hurdle & data["prev1_surface"].isin(["芝", "ダート"])).astype(float)

    h_r1 = np.where(data["prev1_surface"] == "障害", data["prev1_rank"], np.nan)
    h_r2 = np.where(data["prev2_surface"] == "障害", data["prev2_rank"], np.nan)
    h_r3 = np.where(data["prev3_surface"] == "障害", data["prev3_rank"], np.nan)
    h_mat = np.column_stack([h_r1, h_r2, h_r3])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        data["hurdle_prev_avg_rank"] = np.nanmean(h_mat, axis=1)

    if "jockey_id" not in data.columns:
        data["jockey_id"] = "UNKNOWN"
    if "trainer_id" not in data.columns:
        data["trainer_id"] = "UNKNOWN"

    data["jockey_clean"] = _clean_person_name(data["jockey_id"])
    data["trainer_clean"] = _clean_person_name(data["trainer_id"])

    if "prev1_jockey_id" in data.columns:
        data["prev1_jockey_clean"] = _clean_person_name(data["prev1_jockey_id"])
    else:
        data["prev1_jockey_clean"] = "UNKNOWN"

    data["field_size"] = data.groupby("race_id")["horse_num"].transform("count").clip(lower=1).astype(float)
    data["frame_ratio"] = data["horse_num"] / data["field_size"]
    data["abs_weight_diff"] = data["weight_diff"].abs()
    data["weight_ratio"] = data["weight_carried"] / data["horse_weight"].clip(lower=350.0, upper=650.0)

    rank_mat = data[["prev1_rank", "prev2_rank", "prev3_rank"]].to_numpy(dtype=float)
    data["past_runs_count"] = np.sum(~np.isnan(rank_mat), axis=1).astype(float)

    grade_mat = data[["prev1_grade", "prev2_grade", "prev3_grade"]].to_numpy(dtype=float)
    ls1 = _compute_run_level_score(data["prev1_rank"].to_numpy(), data["prev1_grade"].to_numpy())
    ls2 = _compute_run_level_score(data["prev2_rank"].to_numpy(), data["prev2_grade"].to_numpy())
    ls3 = _compute_run_level_score(data["prev3_rank"].to_numpy(), data["prev3_grade"].to_numpy())
    ls_mat = np.column_stack([ls1, ls2, ls3])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        data["avg_prev_rank"] = np.nanmean(rank_mat, axis=1)
        data["best_prev_rank"] = np.nanmin(rank_mat, axis=1)
        data["avg_prev_grade"] = np.nanmean(grade_mat, axis=1)
        data["max_prev_grade"] = np.nanmax(grade_mat, axis=1)
        data["avg_level_score"] = np.nanmean(ls_mat, axis=1)

    data["prev1_level_score"] = ls1
    data["rank_trend"] = data["prev3_rank"] - data["prev1_rank"]

    race_avg_rank = data.groupby("race_id")["avg_prev_rank"].transform("mean")
    data["rel_prev_rank"] = data["avg_prev_rank"] - race_avg_rank

    race_avg_tdiff = data.groupby("race_id")["prev1_time_diff"].transform("mean")
    data["rel_time_diff"] = data["prev1_time_diff"] - race_avg_tdiff

    # レースレベル比較（昇降級差・最高経験格との差・今回メンバー平均レベルとの相対差）
    data["grade_diff"] = data["current_grade"] - data["prev1_grade"]
    data["max_grade_gap"] = data["max_prev_grade"] - data["current_grade"]

    race_avg_pgrade = data.groupby("race_id")["avg_prev_grade"].transform("mean")
    data["race_avg_prev_grade"] = race_avg_pgrade
    data["rel_prev_grade"] = data["avg_prev_grade"] - race_avg_pgrade

    race_avg_lscore = data.groupby("race_id")["avg_level_score"].transform("mean")
    data["rel_level_score"] = data["avg_level_score"] - race_avg_lscore

    # 騎手・厩舎特徴量（強めのベイズ平滑化＋上限キャップで過剰評価を抑制）
    if is_training and "finish_rank" in data.columns:
        data["_is_win"] = (pd.to_numeric(data["finish_rank"], errors="coerce") == 1).astype(float)
        data["_is_place"] = (pd.to_numeric(data["finish_rank"], errors="coerce") <= 3).astype(float)
        base_win = float(data["_is_win"].mean()) if len(data) > 0 else 0.075
        base_place = float(data["_is_place"].mean()) if len(data) > 0 else 0.225

        if "horse_name" in data.columns:
            tmp_h = data[["date", "race_id", "horse_name", "jockey_clean"]].copy()
            tmp_h["_h_norm"] = tmp_h["horse_name"].fillna("").astype(str).str.replace(r"\s+", "", regex=True)
            tmp_h = tmp_h.sort_values(["_h_norm", "date", "race_id"])
            shifted_j = tmp_h.groupby("_h_norm")["jockey_clean"].shift(1).fillna("UNKNOWN")
            shifted_j = shifted_j.where(tmp_h["_h_norm"] != "", "UNKNOWN")
            data.loc[tmp_h.index, "prev1_jockey_clean"] = shifted_j

        data["jockey_win_rate"] = _compute_expanding_bayes_rate(
            data, ["jockey_clean"], "_is_win", base_win, 60.0, upper_cap=JOCKEY_WIN_CAP
        )
        data["jockey_place_rate"] = _compute_expanding_bayes_rate(
            data, ["jockey_clean"], "_is_place", base_place, 60.0, upper_cap=JOCKEY_PLACE_CAP
        )
        data["jockey_surface_win_rate"] = _compute_expanding_bayes_rate(
            data, ["jockey_clean", "surface"], "_is_win", base_win, 45.0, upper_cap=JOCKEY_WIN_CAP
        )
        data["trainer_win_rate"] = _compute_expanding_bayes_rate(
            data, ["trainer_clean"], "_is_win", base_win, 50.0, upper_cap=TRAINER_WIN_CAP
        )
        data["trainer_place_rate"] = _compute_expanding_bayes_rate(
            data, ["trainer_clean"], "_is_place", base_place, 50.0, upper_cap=TRAINER_PLACE_CAP
        )

        j_day_rates = (
            data.groupby(["date", "jockey_clean"], as_index=False)["jockey_win_rate"]
            .first()
            .rename(columns={"jockey_clean": "prev1_jockey_clean", "jockey_win_rate": "_prev_j_rate"})
        )
        data = data.merge(j_day_rates, on=["date", "prev1_jockey_clean"], how="left")
        prev_rate_arr = np.where(
            data["prev1_jockey_clean"] == "UNKNOWN",
            data["jockey_win_rate"],
            data["_prev_j_rate"].fillna(base_win),
        )
        data["jockey_upgrade"] = np.clip(
            data["jockey_win_rate"] - prev_rate_arr,
            -JOCKEY_UPGRADE_CAP,
            JOCKEY_UPGRADE_CAP,
        )

        data = data.drop(columns=["_is_win", "_is_place", "_prev_j_rate"], errors="ignore")
        stats_dict = build_entity_stats_artifact(data)
    else:
        stats_dict = (category_maps or {}).get("stats") or {}
        base_win = float(stats_dict.get("base_win", 0.075))
        base_place = float(stats_dict.get("base_place", 0.225))
        jw_map = stats_dict.get("jockey_win", {})
        jp_map = stats_dict.get("jockey_place", {})
        js_map = stats_dict.get("jockey_surface_win", {})
        tw_map = stats_dict.get("trainer_win", {})
        tp_map = stats_dict.get("trainer_place", {})

        data["jockey_win_rate"] = np.minimum(
            data["jockey_clean"].map(jw_map).fillna(base_win).astype(float),
            JOCKEY_WIN_CAP,
        )
        data["jockey_place_rate"] = np.minimum(
            data["jockey_clean"].map(jp_map).fillna(base_place).astype(float),
            JOCKEY_PLACE_CAP,
        )

        js_keys = data["jockey_clean"] + "|" + data["surface"]
        data["jockey_surface_win_rate"] = np.minimum(
            js_keys.map(js_map).fillna(data["jockey_win_rate"]).astype(float),
            JOCKEY_WIN_CAP,
        )

        data["trainer_win_rate"] = np.minimum(
            data["trainer_clean"].map(tw_map).fillna(base_win).astype(float),
            TRAINER_WIN_CAP,
        )
        data["trainer_place_rate"] = np.minimum(
            data["trainer_clean"].map(tp_map).fillna(base_place).astype(float),
            TRAINER_PLACE_CAP,
        )

        prev_rates = np.minimum(
            data["prev1_jockey_clean"].map(jw_map).fillna(base_win).astype(float),
            JOCKEY_WIN_CAP,
        )
        prev_rates = np.where(data["prev1_jockey_clean"] == "UNKNOWN", data["jockey_win_rate"], prev_rates)
        data["jockey_upgrade"] = np.clip(
            data["jockey_win_rate"] - prev_rates,
            -JOCKEY_UPGRADE_CAP,
            JOCKEY_UPGRADE_CAP,
        )

    if category_maps is None:
        new_maps = {"stats": stats_dict}
        for col in CATEGORICAL_COLS:
            cats = sorted(str(x) for x in set(data[col].unique().tolist()) | {"UNKNOWN"})
            new_maps[col] = cats
            data[col] = pd.Categorical(data[col], categories=cats)
        new_maps["jockey_id"] = sorted(str(x) for x in set(data["jockey_clean"].unique().tolist()))
        new_maps["trainer_id"] = sorted(str(x) for x in set(data["trainer_clean"].unique().tolist()))
        category_maps = new_maps
    else:
        for col in CATEGORICAL_COLS:
            cats = [str(x) for x in category_maps.get(col, ["UNKNOWN"])]
            if "UNKNOWN" not in cats:
                cats.append("UNKNOWN")
            mapped = data[col].where(data[col].isin(cats), "UNKNOWN")
            data[col] = pd.Categorical(mapped, categories=cats)

    return data, category_maps


def calibrate_race_probabilities(
    raw_probs: np.ndarray,
    race_ids: np.ndarray | pd.Series,
    temperature: float = 0.68,
    tail_alpha: float = 1.22,
) -> np.ndarray:
    """
    LightGBMの生出力確率に対して、レース単位でロジット温度スケーリングと
    低確率テール減衰（大穴の勝率インフレ抑制）を適用し、レース内合計1.0に正規化する。
    """
    p_clip = np.clip(np.asarray(raw_probs, dtype=float), 1e-6, 1.0 - 1e-6)
    logits = np.log(p_clip / (1.0 - p_clip))

    adj_logits = np.where(logits < -2.0, -2.0 + (logits + 2.0) * float(tail_alpha), logits)
    scaled = adj_logits / max(float(temperature), 0.10)

    rids = np.asarray(race_ids).astype(str)
    if len(np.unique(rids)) == 1:
        shifted = scaled - np.max(scaled)
        exp_s = np.exp(shifted)
        return exp_s / np.maximum(exp_s.sum(), 1e-12)

    df_tmp = pd.DataFrame({"rid": rids, "s": scaled})
    max_s = df_tmp.groupby("rid")["s"].transform("max").to_numpy()
    exp_s = np.exp(scaled - max_s)
    df_tmp["e"] = exp_s
    sum_e = df_tmp.groupby("rid")["e"].transform("sum").to_numpy()
    return exp_s / np.maximum(sum_e, 1e-12)


def fit_race_calibration(
    raw_probs: np.ndarray,
    y_true: np.ndarray,
    race_ids: np.ndarray | pd.Series,
) -> dict:
    """
    時系列検証データの前半を用いてレース内LogLossを最小化する
    (temperature, tail_alpha) を学習する。
    """
    rids = np.asarray(race_ids).astype(str)
    unique_rids = pd.unique(rids)
    split_n = max(1, len(unique_rids) // 2)
    fit_set = set(unique_rids[:split_n])
    mask = np.isin(rids, list(fit_set))

    rp_fit = np.asarray(raw_probs, dtype=float)[mask]
    yt_fit = np.asarray(y_true, dtype=float)[mask]
    rid_fit = rids[mask]

    best_loss = 1e9
    best_t = 0.68
    best_a = 1.22

    for t in np.linspace(0.35, 1.15, 17):
        for a in (1.00, 1.15, 1.30, 1.50):
            cal = calibrate_race_probabilities(rp_fit, rid_fit, temperature=float(t), tail_alpha=float(a))
            cal_c = np.clip(cal, 1e-7, 1.0 - 1e-7)
            loss = float(-np.mean(yt_fit * np.log(cal_c) + (1.0 - yt_fit) * np.log(1.0 - cal_c)))
            if loss < best_loss:
                best_loss = loss
                best_t = float(t)
                best_a = float(a)

    for t in np.linspace(max(0.25, best_t - 0.08), min(1.30, best_t + 0.08), 17):
        for a in np.linspace(max(1.00, best_a - 0.12), min(1.80, best_a + 0.12), 7):
            cal = calibrate_race_probabilities(rp_fit, rid_fit, temperature=float(t), tail_alpha=float(a))
            cal_c = np.clip(cal, 1e-7, 1.0 - 1e-7)
            loss = float(-np.mean(yt_fit * np.log(cal_c) + (1.0 - yt_fit) * np.log(1.0 - cal_c)))
            if loss < best_loss:
                best_loss = loss
                best_t = float(t)
                best_a = float(a)

    return {"temperature": round(float(best_t), 4), "tail_alpha": round(float(best_a), 4)}


def predict_calibrated_win_probs(race_df: pd.DataFrame, artifact: dict) -> np.ndarray:
    """
    推論用共通関数：出馬表DataFrameとモデルartifactからキャリブレーション済みの
    純粋AI単勝予測確率（合計1.0）を算出して返す。
    """
    model = artifact["model"]
    f_cols = artifact["feature_cols"]
    cat_maps = artifact["category_maps"]
    cal_cfg = artifact.get("calibration") or {"temperature": 0.68, "tail_alpha": 1.22}

    feat_df, _ = create_features(race_df, category_maps=cat_maps, is_training=False)
    raw_probs = model.predict_proba(feat_df[f_cols])[:, 1]
    rids = race_df["race_id"].astype(str) if "race_id" in race_df.columns else np.repeat("SINGLE_RACE", len(race_df))
    return calibrate_race_probabilities(
        raw_probs=raw_probs,
        race_ids=rids,
        temperature=float(cal_cfg.get("temperature", 0.68)),
        tail_alpha=float(cal_cfg.get("tail_alpha", 1.22)),
    )


def main():
    if lgb is None:
        raise ImportError("学習を実行するには lightgbm のインストールが必要です (pip install lightgbm)。")

    hist_path = os.path.join("data", "historical_races.csv")
    if not os.path.exists(hist_path):
        raise FileNotFoundError(f"{hist_path} が見つかりません。先に 05_scrape_history.py でデータを収集してください。")

    raw_df = pd.read_csv(hist_path, dtype={"race_id": str})
    df = normalize_raw_columns(raw_df)
    if "finish_rank" not in df.columns:
        raise KeyError(f"着順列が見つかりません。CSVの実際の列名: {list(raw_df.columns)}")

    df["finish_rank"] = pd.to_numeric(df["finish_rank"], errors="coerce")
    df = df.dropna(subset=["finish_rank"]).copy()
    df["win_odds"] = pd.to_numeric(df["win_odds"], errors="coerce").fillna(25.0)
    df = df.sort_values(["date", "race_id", "horse_num"]).reset_index(drop=True)

    n_total_races = int(df["race_id"].nunique())
    print(f"読み込み完了: {n_total_races:,} レース / {len(df):,} 行")

    df["target"] = (df["finish_rank"] == 1).astype(int)

    full_feat, _ = create_features(df, category_maps=None, is_training=True)

    unique_races = full_feat["race_id"].drop_duplicates().tolist()
    split_idx = int(len(unique_races) * 0.85)
    train_races = set(unique_races[:split_idx])
    val_races = set(unique_races[split_idx:])

    train_mask = full_feat["race_id"].isin(train_races)
    val_mask = full_feat["race_id"].isin(val_races)

    X_train = full_feat[train_mask].copy()
    X_val = full_feat[val_mask].copy()
    y_train = X_train["target"].to_numpy()
    y_val = X_val["target"].to_numpy()

    cat_maps = {"stats": build_entity_stats_artifact(df)}
    for col in CATEGORICAL_COLS:
        cats = sorted(str(x) for x in set(full_feat[col].astype(str).unique().tolist()) | {"UNKNOWN"})
        cat_maps[col] = cats
        X_train[col] = pd.Categorical(X_train[col].astype(str), categories=cats)
        X_val[col] = pd.Categorical(X_val[col].astype(str), categories=cats)
    cat_maps["jockey_id"] = sorted(str(x) for x in set(full_feat["jockey_clean"].unique().tolist()))
    cat_maps["trainer_id"] = sorted(str(x) for x in set(full_feat["trainer_clean"].unique().tolist()))

    print("AIモデルを学習中（騎手ブレーキ＋レースレベル評価＋初障害＋NaN欠損保持）...")
    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=1200,
        learning_rate=0.03,
        num_leaves=31,
        max_depth=6,
        min_child_samples=45,
        subsample_for_bin=50000,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.5,
        reg_lambda=3.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    model.fit(
        X_train[FEATURE_COLS],
        y_train,
        eval_set=[(X_val[FEATURE_COLS], y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=60, verbose=False)],
    )

    raw_val_probs = model.predict_proba(X_val[FEATURE_COLS])[:, 1]
    auc = roc_auc_score(y_val, raw_val_probs)

    cal_params = fit_race_calibration(raw_val_probs, y_val, X_val["race_id"].to_numpy())
    X_val["raw_p"] = raw_val_probs
    X_val["naive_p"] = X_val["raw_p"] / X_val.groupby("race_id")["raw_p"].transform("sum")
    X_val["cal_p"] = calibrate_race_probabilities(
        raw_val_probs,
        X_val["race_id"].to_numpy(),
        temperature=cal_params["temperature"],
        tail_alpha=cal_params["tail_alpha"],
    )

    val_unique = pd.unique(X_val["race_id"])
    eval_rids = set(val_unique[len(val_unique) // 2 :])
    eval_df = X_val[X_val["race_id"].isin(eval_rids)].copy()

    ll_naive = log_loss(eval_df["target"], np.clip(eval_df["naive_p"], 1e-7, 1.0 - 1e-7))
    ll_cal = log_loss(eval_df["target"], np.clip(eval_df["cal_p"], 1e-7, 1.0 - 1e-7))

    print(f"検証結果（直近 {len(val_races):,} レース）: ROC-AUC = {auc:.4f}")
    print(f"キャリブレーション: temperature={cal_params['temperature']}, tail_alpha={cal_params['tail_alpha']}")
    print(f"未知レース後半（{len(eval_rids):,}R）LogLoss: 補正前 {ll_naive:.4f} -> 補正後 {ll_cal:.4f}")

    booster_str = str(model.booster_.model_to_string())
    os.makedirs("models", exist_ok=True)
    artifact = {
        "booster_str": booster_str,
        "feature_cols": [str(c) for c in FEATURE_COLS],
        "category_maps": cat_maps,
        "calibration": {
            "temperature": float(cal_params["temperature"]),
            "tail_alpha": float(cal_params["tail_alpha"]),
        },
        "n_races": int(n_total_races),
    }
    out_path = os.path.join("models", "keiba_lgbm.pkl")
    joblib.dump(artifact, out_path, protocol=4)
    print(f"騎手ブレーキ＋レースレベル評価モデルを {out_path} に保存しました。")


if __name__ == "__main__":
    main()
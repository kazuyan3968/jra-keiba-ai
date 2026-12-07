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

HORSE_FEATURE_COLS = [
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
    "trainer_excess_win",
    "trainer_excess_place",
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
    # --- ローテーション・条件替わり・馬自身のコース/距離適性 ---
    "days_since_prev",
    "is_long_layoff",
    "dist_diff",
    "abs_dist_diff",
    "surface_change",
    "horse_career_runs",
    "horse_career_place_rate",
    "horse_same_surf_place_rate",
    "horse_same_venue_place_rate",
    "horse_same_dist_place_rate",
    # --- 新馬戦・血統（父・母父）特徴量 ---
    "is_shinba",
    "rel_horse_weight",
    "trainer_shinba_excess_place",
    "jockey_shinba_excess_place",
    "sire_excess_place",
    "sire_surface_excess_place",
    "sire_shinba_excess_place",
    "bms_excess_place",
]

JOCKEY_EXCESS_COLS = [
    "jockey_excess_win",
    "jockey_excess_place",
    "jockey_surface_excess_win",
    "jockey_excess_upgrade",
]

FEATURE_COLS = HORSE_FEATURE_COLS + JOCKEY_EXCESS_COLS

EXCESS_RATE_CLIP = 0.045
TRAINER_EXCESS_CLIP = 0.030
FLAT_JOCKEY_LOGIT_CAP = 0.14
HURDLE_JOCKEY_LOGIT_CAP = 0.22


class PureLGBMBooster:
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


def compute_bounded_jockey_logit_adj(
    X_df: pd.DataFrame,
    jockey_cfg: dict | None,
    target_mode: str = "win",
) -> np.ndarray:
    n = len(X_df)
    if not jockey_cfg or not isinstance(X_df, pd.DataFrame):
        return np.zeros(n, dtype=float)

    weight = float(jockey_cfg.get("weight", 0.0))
    if abs(weight) < 1e-9:
        return np.zeros(n, dtype=float)

    flat_cap = float(jockey_cfg.get("flat_cap", FLAT_JOCKEY_LOGIT_CAP))
    hurdle_cap = float(jockey_cfg.get("hurdle_cap", HURDLE_JOCKEY_LOGIT_CAP))

    j_ex_w = pd.to_numeric(X_df["jockey_excess_win"], errors="coerce").fillna(0.0).to_numpy(dtype=float) if "jockey_excess_win" in X_df.columns else np.zeros(n)
    j_ex_p = pd.to_numeric(X_df["jockey_excess_place"], errors="coerce").fillna(0.0).to_numpy(dtype=float) if "jockey_excess_place" in X_df.columns else np.zeros(n)
    j_ex_s = pd.to_numeric(X_df["jockey_surface_excess_win"], errors="coerce").fillna(0.0).to_numpy(dtype=float) if "jockey_surface_excess_win" in X_df.columns else j_ex_w
    j_up = pd.to_numeric(X_df["jockey_excess_upgrade"], errors="coerce").fillna(0.0).to_numpy(dtype=float) if "jockey_excess_upgrade" in X_df.columns else np.zeros(n)
    is_h = (pd.to_numeric(X_df["is_hurdle_race"], errors="coerce").fillna(0.0).to_numpy(dtype=float) > 0.5) if "is_hurdle_race" in X_df.columns else np.zeros(n, dtype=bool)

    if target_mode == "place":
        signal = 0.60 * j_ex_p + 0.25 * j_ex_w + 0.15 * j_up
    else:
        signal = 0.45 * j_ex_w + 0.35 * j_ex_s + 0.20 * j_up

    raw_adj = weight * signal
    caps = np.where(is_h, hurdle_cap, flat_cap)
    return np.clip(raw_adj, -caps, caps)


class BoosterBinaryWrapper:
    def __init__(
        self,
        booster_str: str,
        horse_feature_cols: list[str] | None = None,
        jockey_cfg: dict | None = None,
        target_mode: str = "win",
    ):
        self.booster_str = str(booster_str)
        self.horse_feature_cols = list(horse_feature_cols) if horse_feature_cols else None
        self.jockey_cfg = dict(jockey_cfg) if jockey_cfg else None
        self.target_mode = str(target_mode)
        if lgb is not None:
            self._booster = lgb.Booster(model_str=self.booster_str)
        else:
            self._booster = PureLGBMBooster(self.booster_str)

    def predict_proba(self, X) -> np.ndarray:
        if isinstance(X, pd.DataFrame) and self.horse_feature_cols:
            X_tree = X.reindex(columns=self.horse_feature_cols)
        else:
            X_tree = X

        p1 = np.asarray(self._booster.predict(X_tree), dtype=float).reshape(-1)
        p1 = np.clip(p1, 1e-6, 1.0 - 1e-6)

        if isinstance(X, pd.DataFrame) and self.jockey_cfg:
            j_adj = compute_bounded_jockey_logit_adj(X, self.jockey_cfg, target_mode=self.target_mode)
            logits = np.log(p1 / (1.0 - p1)) + j_adj
            p1 = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))

        p1 = np.clip(p1, 1e-7, 1.0 - 1e-7)
        return np.column_stack([1.0 - p1, p1])


def load_model_artifact(path: str = "models/keiba_lgbm.pkl") -> dict:
    raw_obj = joblib.load(path)
    if not isinstance(raw_obj, dict):
        raise ValueError("モデルファイル形式が不正です。")
    art = dict(raw_obj)
    horse_cols = art.get("horse_feature_cols")
    if "booster_str" in art and art["booster_str"]:
        art["model"] = BoosterBinaryWrapper(
            art["booster_str"],
            horse_feature_cols=horse_cols,
            jockey_cfg=art.get("win_jockey_cfg"),
            target_mode="win",
        )
    if "place_booster_str" in art and art["place_booster_str"]:
        art["place_model"] = BoosterBinaryWrapper(
            art["place_booster_str"],
            horse_feature_cols=horse_cols,
            jockey_cfg=art.get("place_jockey_cfg"),
            target_mode="place",
        )
    return art


def parse_race_grade_series(title_series: pd.Series, default_val: float = 1.0) -> np.ndarray:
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


def _dist_bucket_series(dist_s: pd.Series) -> pd.Series:
    d = pd.to_numeric(dist_s, errors="coerce").fillna(1800.0)
    b = (np.round(d / 400.0) * 400).astype(int).astype(str)
    return b


def _attach_pedigree_columns(df: pd.DataFrame) -> pd.DataFrame:
    """data/pedigree_cache.csv から父(sire)・母父(bms)を安全に補完し、sire_clean / bms_clean を付与する"""
    ped_path = os.path.join("data", "pedigree_cache.csv")
    sire_map: dict[str, str] = {}
    bms_map: dict[str, str] = {}
    if os.path.exists(ped_path) and "horse_id" in df.columns:
        try:
            ped_df = pd.read_csv(ped_path, dtype=str).drop_duplicates(subset=["horse_id"], keep="last")
            hid_keys = ped_df["horse_id"].fillna("").astype(str).str.strip()
            if "sire" in ped_df.columns:
                sire_map = dict(zip(hid_keys, ped_df["sire"].fillna("UNKNOWN").astype(str).str.strip()))
            if "bms" in ped_df.columns:
                bms_map = dict(zip(hid_keys, ped_df["bms"].fillna("UNKNOWN").astype(str).str.strip()))
        except Exception:
            pass

    if "horse_id" in df.columns:
        hid_s = df["horse_id"].fillna("").astype(str).str.strip()
    else:
        hid_s = pd.Series("", index=df.index, dtype="object")

    if "sire" in df.columns:
        sire_raw = df["sire"].fillna("").astype(str).str.strip()
        sire_fill = hid_s.map(sire_map).fillna("UNKNOWN")
        sire_val = sire_raw.where((sire_raw != "") & (sire_raw != "UNKNOWN"), sire_fill)
    else:
        sire_val = hid_s.map(sire_map).fillna("UNKNOWN")

    if "bms" in df.columns:
        bms_raw = df["bms"].fillna("").astype(str).str.strip()
        bms_fill = hid_s.map(bms_map).fillna("UNKNOWN")
        bms_val = bms_raw.where((bms_raw != "") & (bms_raw != "UNKNOWN"), bms_fill)
    else:
        bms_val = hid_s.map(bms_map).fillna("UNKNOWN")

    df["sire_clean"] = sire_val.fillna("UNKNOWN").astype(str).str.strip().replace("", "UNKNOWN")
    df["bms_clean"] = bms_val.fillna("UNKNOWN").astype(str).str.strip().replace("", "UNKNOWN")
    return df


def normalize_raw_columns(df: pd.DataFrame) -> pd.DataFrame:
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


def _compute_mkt_win_and_place(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    if "win_odds" in df.columns:
        odds = pd.to_numeric(df["win_odds"], errors="coerce").fillna(25.0).clip(lower=1.05, upper=500.0).to_numpy(dtype=float)
    else:
        odds = np.full(len(df), 25.0, dtype=float)
    raw_m = 1.0 / odds
    tmp = pd.DataFrame({"rid": df["race_id"].astype(str).to_numpy(), "m": raw_m})
    sum_m = tmp.groupby("rid")["m"].transform("sum").to_numpy(dtype=float)
    mkt_win = np.clip(raw_m / np.maximum(sum_m, 1e-9), 1e-5, 0.92)

    raw_pl = 1.0 - np.power(1.0 - mkt_win, 2.7)
    tmp["pl"] = raw_pl
    cnt = tmp.groupby("rid")["pl"].transform("count").to_numpy(dtype=float)
    sum_pl = tmp.groupby("rid")["pl"].transform("sum").to_numpy(dtype=float)
    target_pl = np.minimum(3.0, cnt)
    mkt_place = np.clip(raw_pl * (target_pl / np.maximum(sum_pl, 1e-9)), 1e-4, 0.96)
    return mkt_win, mkt_place


def _compute_expanding_bayes_excess(
    df: pd.DataFrame,
    group_cols: list[str],
    excess_col: str,
    prior_weight: float,
    clip_abs: float,
) -> np.ndarray:
    day_grp = (
        df.groupby(["date"] + group_cols, as_index=False)
        .agg(_cnt=(excess_col, "count"), _sum=(excess_col, "sum"))
        .sort_values("date")
    )
    day_grp["_cum_cnt"] = day_grp.groupby(group_cols)["_cnt"].cumsum() - day_grp["_cnt"]
    day_grp["_cum_sum"] = day_grp.groupby(group_cols)["_sum"].cumsum() - day_grp["_sum"]
    day_grp["_val"] = day_grp["_cum_sum"] / (day_grp["_cum_cnt"] + float(prior_weight))
    merged = df[["date"] + group_cols].merge(
        day_grp[["date"] + group_cols + ["_val"]],
        on=["date"] + group_cols,
        how="left",
    )
    arr = merged["_val"].fillna(0.0).to_numpy(dtype=float)
    return np.clip(arr, -float(clip_abs), float(clip_abs))


def _compute_run_level_score(rank_arr: np.ndarray, grade_arr: np.ndarray) -> np.ndarray:
    r = np.asarray(rank_arr, dtype=float)
    g = np.asarray(grade_arr, dtype=float)
    valid = (~np.isnan(r)) & (~np.isnan(g))
    out = np.full(len(r), np.nan, dtype=float)
    r_clip = np.clip(r[valid], 1.0, 18.0)
    g_clip = np.clip(g[valid], 0.5, 5.5)
    out[valid] = g_clip * (10.0 / (r_clip + 2.0))
    return out


def build_entity_stats_artifact(train_df: pd.DataFrame) -> dict:
    df = normalize_raw_columns(train_df).reset_index(drop=True)
    if "race_id" not in df.columns:
        df["race_id"] = "SINGLE_RACE"
    df["race_id"] = df["race_id"].astype(str)
    df["jockey_clean"] = _clean_person_name(df["jockey_id"])
    df["trainer_clean"] = _clean_person_name(df["trainer_id"])
    df["surface_clean"] = _normalize_surface_series(df["surface"]).replace("UNKNOWN", "芝")
    if "race_title" in df.columns:
        df.loc[df["race_title"].fillna("").astype(str).str.contains("障害", regex=False), "surface_clean"] = "障害"

    df["is_win"] = (pd.to_numeric(df["finish_rank"], errors="coerce") == 1).astype(float)
    df["is_place"] = (pd.to_numeric(df["finish_rank"], errors="coerce") <= 3).astype(float)

    mkt_win, mkt_place = _compute_mkt_win_and_place(df)
    df["excess_win"] = df["is_win"].to_numpy(dtype=float) - mkt_win
    df["excess_place"] = df["is_place"].to_numpy(dtype=float) - mkt_place

    df = _attach_pedigree_columns(df)
    is_shinba_mask = (
        df["race_title"].fillna("").astype(str).str.contains("新馬", regex=False)
        if "race_title" in df.columns
        else pd.Series(False, index=df.index)
    )
    shinba_df = df[is_shinba_mask].copy()

    def _agg_excess_on(sub_df: pd.DataFrame, cols: list[str], col_name: str, prior_w: float, clip_abs: float) -> dict:
        if sub_df.empty:
            return {}
        g = sub_df.groupby(cols).agg(cnt=(col_name, "count"), s=(col_name, "sum"))
        vals = (g["s"] / (g["cnt"] + float(prior_w))).clip(lower=-clip_abs, upper=clip_abs)
        if len(cols) == 1:
            return {str(k): round(float(v), 5) for k, v in vals.items() if str(k) != "UNKNOWN"}
        return {
            "|".join(str(x) for x in k): round(float(v), 5)
            for k, v in vals.items()
            if str(k[0]) != "UNKNOWN"
        }

    stats_out = {
        "jockey_excess_win": _agg_excess_on(df, ["jockey_clean"], "excess_win", 80.0, EXCESS_RATE_CLIP),
        "jockey_excess_place": _agg_excess_on(df, ["jockey_clean"], "excess_place", 80.0, EXCESS_RATE_CLIP),
        "jockey_surface_excess_win": _agg_excess_on(df, ["jockey_clean", "surface_clean"], "excess_win", 50.0, EXCESS_RATE_CLIP),
        "trainer_excess_win": _agg_excess_on(df, ["trainer_clean"], "excess_win", 80.0, TRAINER_EXCESS_CLIP),
        "trainer_excess_place": _agg_excess_on(df, ["trainer_clean"], "excess_place", 80.0, TRAINER_EXCESS_CLIP),
        # 新馬戦・血統（父・母父）集計
        "trainer_shinba_excess_place": _agg_excess_on(shinba_df, ["trainer_clean"], "excess_place", 25.0, TRAINER_EXCESS_CLIP),
        "jockey_shinba_excess_place": _agg_excess_on(shinba_df, ["jockey_clean"], "excess_place", 25.0, EXCESS_RATE_CLIP),
        "sire_excess_place": _agg_excess_on(df, ["sire_clean"], "excess_place", 60.0, EXCESS_RATE_CLIP),
        "sire_surface_excess_place": _agg_excess_on(df, ["sire_clean", "surface_clean"], "excess_place", 40.0, EXCESS_RATE_CLIP),
        "sire_shinba_excess_place": _agg_excess_on(shinba_df, ["sire_clean"], "excess_place", 20.0, EXCESS_RATE_CLIP),
        "bms_excess_place": _agg_excess_on(df, ["bms_clean"], "excess_place", 60.0, TRAINER_EXCESS_CLIP),
    }

    if "horse_name" in df.columns:
        df["_h_norm"] = df["horse_name"].fillna("").astype(str).str.replace(r"\s+", "", regex=True)
        df["_dist_b"] = _dist_bucket_series(df["distance"])
        df["_venue_c"] = df["venue"].fillna("UNKNOWN").astype(str).str.strip()
        h_valid = df[df["_h_norm"] != ""].sort_values(["_h_norm", "date", "race_id"])

        def _agg_horse_place(cols: list[str], prior_w: float, prior_p: float = 0.22) -> dict:
            g = h_valid.groupby(cols).agg(cnt=("is_place", "count"), s=("is_place", "sum"))
            vals = (g["s"] + prior_w * prior_p) / (g["cnt"] + prior_w)
            if len(cols) == 1:
                return {str(k): round(float(v), 4) for k, v in vals.items()}
            return {"|".join(str(x) for x in k): round(float(v), 4) for k, v in vals.items()}

        h_cnt = h_valid.groupby("_h_norm")["is_place"].count()
        last_rows = h_valid.groupby("_h_norm").tail(1)
        stats_out["horse_career_runs"] = {str(k): int(v) for k, v in h_cnt.items()}
        stats_out["horse_career_place_rate"] = _agg_horse_place(["_h_norm"], 4.0)
        stats_out["horse_same_surf_place_rate"] = _agg_horse_place(["_h_norm", "surface_clean"], 3.0)
        stats_out["horse_same_venue_place_rate"] = _agg_horse_place(["_h_norm", "_venue_c"], 3.0)
        stats_out["horse_same_dist_place_rate"] = _agg_horse_place(["_h_norm", "_dist_b"], 3.0)
        stats_out["horse_last_date"] = dict(zip(last_rows["_h_norm"].astype(str), last_rows["date"].astype(str)))
        stats_out["horse_last_dist"] = dict(zip(last_rows["_h_norm"].astype(str), pd.to_numeric(last_rows["distance"], errors="coerce").fillna(1800.0).astype(float)))
        stats_out["horse_last_surf"] = dict(zip(last_rows["_h_norm"].astype(str), last_rows["surface_clean"].astype(str)))

    return stats_out


def create_features(
    df: pd.DataFrame,
    category_maps: dict | None = None,
    is_training: bool = False,
) -> tuple[pd.DataFrame, dict]:
    data = normalize_raw_columns(df).reset_index(drop=True)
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

    is_hurdle = (data["surface"] == "障害").to_numpy(dtype=bool)
    data["is_hurdle_race"] = is_hurdle.astype(float)

    data["_h_norm"] = (
        data["horse_name"].fillna("").astype(str).str.replace(r"\s+", "", regex=True)
        if "horse_name" in data.columns
        else ""
    )
    data["_dist_b"] = _dist_bucket_series(data["distance"])
    cur_dt = pd.to_datetime(data["date"], errors="coerce")

    if is_training and "horse_name" in data.columns:
        tmp_h = data[["date", "race_id", "_h_norm", "current_grade", "surface", "distance", "venue", "_dist_b"]].copy()
        tmp_h["_dt"] = cur_dt
        tmp_h["_rank_num"] = pd.to_numeric(data["finish_rank"], errors="coerce") if "finish_rank" in data.columns else np.nan
        tmp_h["_is_pl"] = (tmp_h["_rank_num"] <= 3).astype(float)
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

        prev_dt = tmp_h.groupby("_h_norm")["_dt"].shift(1)
        days_gap = (tmp_h["_dt"] - prev_dt).dt.days.where(valid_h, np.nan).clip(lower=1.0, upper=365.0)
        data.loc[tmp_h.index, "days_since_prev"] = days_gap.to_numpy(dtype=float)

        prev_dist = tmp_h.groupby("_h_norm")["distance"].shift(1).where(valid_h, np.nan)
        data.loc[tmp_h.index, "dist_diff"] = (tmp_h["distance"] - prev_dist).to_numpy(dtype=float)

        c_cnt = tmp_h.groupby("_h_norm").cumcount().astype(float)
        c_pl = tmp_h.groupby("_h_norm")["_is_pl"].cumsum() - tmp_h["_is_pl"]
        data.loc[tmp_h.index, "horse_career_runs"] = np.where(valid_h, c_cnt, 0.0)
        data.loc[tmp_h.index, "horse_career_place_rate"] = np.where(valid_h, (c_pl + 4.0 * 0.22) / (c_cnt + 4.0), 0.22)

        for grp_col, out_col in (
            ("surface", "horse_same_surf_place_rate"),
            ("venue", "horse_same_venue_place_rate"),
            ("_dist_b", "horse_same_dist_place_rate"),
        ):
            g_cnt = tmp_h.groupby(["_h_norm", grp_col]).cumcount().astype(float)
            g_pl = tmp_h.groupby(["_h_norm", grp_col])["_is_pl"].cumsum() - tmp_h["_is_pl"]
            data.loc[tmp_h.index, out_col] = np.where(valid_h, (g_pl + 3.0 * 0.22) / (g_cnt + 3.0), 0.22)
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

        stats_inf = (category_maps or {}).get("stats") or {}
        h_runs_map = stats_inf.get("horse_career_runs", {})
        h_pl_map = stats_inf.get("horse_career_place_rate", {})
        h_sf_map = stats_inf.get("horse_same_surf_place_rate", {})
        h_vn_map = stats_inf.get("horse_same_venue_place_rate", {})
        h_ds_map = stats_inf.get("horse_same_dist_place_rate", {})
        h_ld_map = stats_inf.get("horse_last_date", {})
        h_ldist_map = stats_inf.get("horse_last_dist", {})
        h_lsurf_map = stats_inf.get("horse_last_surf", {})

        data["horse_career_runs"] = data["_h_norm"].map(h_runs_map).fillna(0.0).astype(float)
        data["horse_career_place_rate"] = data["_h_norm"].map(h_pl_map).fillna(0.22).astype(float)
        data["horse_same_surf_place_rate"] = (data["_h_norm"] + "|" + data["surface"]).map(h_sf_map).fillna(0.22).astype(float)
        data["horse_same_venue_place_rate"] = (data["_h_norm"] + "|" + data["venue"]).map(h_vn_map).fillna(0.22).astype(float)
        data["horse_same_dist_place_rate"] = (data["_h_norm"] + "|" + data["_dist_b"]).map(h_ds_map).fillna(0.22).astype(float)

        last_dt = pd.to_datetime(data["_h_norm"].map(h_ld_map), errors="coerce")
        days_gap_inf = (cur_dt - last_dt).dt.days
        data["days_since_prev"] = np.where((days_gap_inf >= 1) & (days_gap_inf <= 365), days_gap_inf, np.nan)

        last_dist = pd.to_numeric(data["_h_norm"].map(h_ldist_map), errors="coerce")
        data["dist_diff"] = data["distance"] - last_dist

        last_surf = data["_h_norm"].map(h_lsurf_map).fillna("UNKNOWN")
        data["prev1_surface"] = np.where(data["prev1_surface"] == "UNKNOWN", last_surf, data["prev1_surface"])

    data["is_long_layoff"] = (data["days_since_prev"] >= 90.0).astype(float)
    data["abs_dist_diff"] = data["dist_diff"].abs()
    data["surface_change"] = ((data["prev1_surface"] != "UNKNOWN") & (data["prev1_surface"] != data["surface"])).astype(float)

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

    # 新馬戦・馬格・血統（父・母父）の下準備
    data["is_shinba"] = (
        data["race_title"].fillna("").astype(str).str.contains("新馬", regex=False).astype(float)
        if "race_title" in data.columns
        else 0.0
    )
    race_avg_w = data.groupby("race_id")["horse_weight"].transform("mean")
    data["rel_horse_weight"] = data["horse_weight"] - race_avg_w
    data = _attach_pedigree_columns(data)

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

    data["grade_diff"] = data["current_grade"] - data["prev1_grade"]
    data["max_grade_gap"] = data["max_prev_grade"] - data["current_grade"]

    race_avg_pgrade = data.groupby("race_id")["avg_prev_grade"].transform("mean")
    data["race_avg_prev_grade"] = race_avg_pgrade
    data["rel_prev_grade"] = data["avg_prev_grade"] - race_avg_pgrade

    race_avg_lscore = data.groupby("race_id")["avg_level_score"].transform("mean")
    data["rel_level_score"] = data["avg_level_score"] - race_avg_lscore

    if is_training and "finish_rank" in data.columns:
        is_w = (pd.to_numeric(data["finish_rank"], errors="coerce") == 1).astype(float).to_numpy()
        is_p = (pd.to_numeric(data["finish_rank"], errors="coerce") <= 3).astype(float).to_numpy()
        mkt_w, mkt_p = _compute_mkt_win_and_place(data)
        data["_ex_w"] = is_w - mkt_w
        data["_ex_p"] = is_p - mkt_p

        if "horse_name" in data.columns:
            tmp_h = data[["date", "race_id", "_h_norm", "jockey_clean"]].copy()
            tmp_h = tmp_h.sort_values(["_h_norm", "date", "race_id"])
            shifted_j = tmp_h.groupby("_h_norm")["jockey_clean"].shift(1).fillna("UNKNOWN")
            shifted_j = shifted_j.where(tmp_h["_h_norm"] != "", "UNKNOWN")
            data.loc[tmp_h.index, "prev1_jockey_clean"] = shifted_j

        data["jockey_excess_win"] = _compute_expanding_bayes_excess(data, ["jockey_clean"], "_ex_w", 80.0, EXCESS_RATE_CLIP)
        data["jockey_excess_place"] = _compute_expanding_bayes_excess(data, ["jockey_clean"], "_ex_p", 80.0, EXCESS_RATE_CLIP)
        data["jockey_surface_excess_win"] = _compute_expanding_bayes_excess(data, ["jockey_clean", "surface"], "_ex_w", 50.0, EXCESS_RATE_CLIP)
        data["trainer_excess_win"] = _compute_expanding_bayes_excess(data, ["trainer_clean"], "_ex_w", 80.0, TRAINER_EXCESS_CLIP)
        data["trainer_excess_place"] = _compute_expanding_bayes_excess(data, ["trainer_clean"], "_ex_p", 80.0, TRAINER_EXCESS_CLIP)

        # 血統（父・母父）の超過3着内率（UNKNOWNは0.0固定）
        sire_ex_p = _compute_expanding_bayes_excess(data, ["sire_clean"], "_ex_p", 60.0, EXCESS_RATE_CLIP)
        sire_sf_ex_p = _compute_expanding_bayes_excess(data, ["sire_clean", "surface"], "_ex_p", 40.0, EXCESS_RATE_CLIP)
        bms_ex_p = _compute_expanding_bayes_excess(data, ["bms_clean"], "_ex_p", 60.0, TRAINER_EXCESS_CLIP)
        data["sire_excess_place"] = np.where(data["sire_clean"] == "UNKNOWN", 0.0, sire_ex_p)
        data["sire_surface_excess_place"] = np.where(data["sire_clean"] == "UNKNOWN", 0.0, sire_sf_ex_p)
        data["bms_excess_place"] = np.where(data["bms_clean"] == "UNKNOWN", 0.0, bms_ex_p)

        # 新馬戦限定の超過3着内率（新馬戦以外の行は0.0）
        sh_mask = data["is_shinba"] > 0.5
        for col_out, grp_col, pw, clp in (
            ("trainer_shinba_excess_place", "trainer_clean", 25.0, TRAINER_EXCESS_CLIP),
            ("jockey_shinba_excess_place", "jockey_clean", 25.0, EXCESS_RATE_CLIP),
            ("sire_shinba_excess_place", "sire_clean", 20.0, EXCESS_RATE_CLIP),
        ):
            data[col_out] = 0.0
            if sh_mask.any():
                sh_sub = data.loc[sh_mask].copy()
                sh_vals = _compute_expanding_bayes_excess(sh_sub, [grp_col], "_ex_p", pw, clp)
                sh_vals = np.where(sh_sub[grp_col] == "UNKNOWN", 0.0, sh_vals)
                data.loc[sh_mask, col_out] = sh_vals

        j_day = (
            data.groupby(["date", "jockey_clean"], as_index=False)["jockey_excess_win"]
            .first()
            .rename(columns={"jockey_clean": "prev1_jockey_clean", "jockey_excess_win": "_prev_j_ex"})
        )
        data = data.merge(j_day, on=["date", "prev1_jockey_clean"], how="left")
        prev_ex_arr = np.where(
            data["prev1_jockey_clean"] == "UNKNOWN",
            data["jockey_excess_win"],
            data["_prev_j_ex"].fillna(0.0),
        )
        data["jockey_excess_upgrade"] = np.clip(data["jockey_excess_win"] - prev_ex_arr, -0.03, 0.03)

        data = data.drop(columns=["_ex_w", "_ex_p", "_prev_j_ex"], errors="ignore")
        stats_dict = build_entity_stats_artifact(data)
    else:
        stats_dict = (category_maps or {}).get("stats") or {}
        jew_map = stats_dict.get("jockey_excess_win", {})
        jep_map = stats_dict.get("jockey_excess_place", {})
        jsew_map = stats_dict.get("jockey_surface_excess_win", {})
        tew_map = stats_dict.get("trainer_excess_win", {})
        tep_map = stats_dict.get("trainer_excess_place", {})

        data["jockey_excess_win"] = np.clip(
            data["jockey_clean"].map(jew_map).fillna(0.0).astype(float),
            -EXCESS_RATE_CLIP,
            EXCESS_RATE_CLIP,
        )
        data["jockey_excess_place"] = np.clip(
            data["jockey_clean"].map(jep_map).fillna(0.0).astype(float),
            -EXCESS_RATE_CLIP,
            EXCESS_RATE_CLIP,
        )
        js_keys = data["jockey_clean"] + "|" + data["surface"]
        data["jockey_surface_excess_win"] = np.clip(
            js_keys.map(jsew_map).fillna(data["jockey_excess_win"]).astype(float),
            -EXCESS_RATE_CLIP,
            EXCESS_RATE_CLIP,
        )
        data["trainer_excess_win"] = np.clip(
            data["trainer_clean"].map(tew_map).fillna(0.0).astype(float),
            -TRAINER_EXCESS_CLIP,
            TRAINER_EXCESS_CLIP,
        )
        data["trainer_excess_place"] = np.clip(
            data["trainer_clean"].map(tep_map).fillna(0.0).astype(float),
            -TRAINER_EXCESS_CLIP,
            TRAINER_EXCESS_CLIP,
        )

        # 新馬戦・血統特徴量の推論時マッピング
        t_sh_map = stats_dict.get("trainer_shinba_excess_place", {})
        j_sh_map = stats_dict.get("jockey_shinba_excess_place", {})
        s_ep_map = stats_dict.get("sire_excess_place", {})
        s_sf_map = stats_dict.get("sire_surface_excess_place", {})
        s_sh_map = stats_dict.get("sire_shinba_excess_place", {})
        b_ep_map = stats_dict.get("bms_excess_place", {})

        data["trainer_shinba_excess_place"] = np.where(
            data["is_shinba"] > 0.5,
            data["trainer_clean"].map(t_sh_map).fillna(0.0).astype(float),
            0.0,
        )
        data["jockey_shinba_excess_place"] = np.where(
            data["is_shinba"] > 0.5,
            data["jockey_clean"].map(j_sh_map).fillna(0.0).astype(float),
            0.0,
        )
        data["sire_excess_place"] = np.where(
            data["sire_clean"] == "UNKNOWN",
            0.0,
            data["sire_clean"].map(s_ep_map).fillna(0.0).astype(float),
        )
        ss_keys = data["sire_clean"] + "|" + data["surface"]
        data["sire_surface_excess_place"] = np.where(
            data["sire_clean"] == "UNKNOWN",
            0.0,
            ss_keys.map(s_sf_map).fillna(data["sire_excess_place"]).astype(float),
        )
        data["sire_shinba_excess_place"] = np.where(
            (data["is_shinba"] > 0.5) & (data["sire_clean"] != "UNKNOWN"),
            data["sire_clean"].map(s_sh_map).fillna(0.0).astype(float),
            0.0,
        )
        data["bms_excess_place"] = np.where(
            data["bms_clean"] == "UNKNOWN",
            0.0,
            data["bms_clean"].map(b_ep_map).fillna(0.0).astype(float),
        )

        prev_ex = np.clip(
            data["prev1_jockey_clean"].map(jew_map).fillna(0.0).astype(float),
            -EXCESS_RATE_CLIP,
            EXCESS_RATE_CLIP,
        )
        prev_ex = np.where(data["prev1_jockey_clean"] == "UNKNOWN", data["jockey_excess_win"], prev_ex)
        data["jockey_excess_upgrade"] = np.clip(data["jockey_excess_win"] - prev_ex, -0.03, 0.03)

    data = data.drop(columns=["_h_norm", "_dist_b"], errors="ignore")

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
    temperature: float = 0.85,
    tail_alpha: float = 1.25,
) -> np.ndarray:
    p_clip = np.clip(np.asarray(raw_probs, dtype=float), 1e-6, 1.0 - 1e-6)
    logits = np.log(p_clip / (1.0 - p_clip))

    adj_logits = np.where(logits < -2.0, -2.0 + (logits + 2.0) * float(tail_alpha), logits)
    scaled = adj_logits / max(float(temperature), 0.15)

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


def calibrate_place_probabilities(
    raw_probs: np.ndarray,
    race_ids: np.ndarray | pd.Series,
    temperature: float = 1.0,
) -> np.ndarray:
    p_clip = np.clip(np.asarray(raw_probs, dtype=float), 1e-6, 1.0 - 1e-6)
    z = np.log(p_clip / (1.0 - p_clip)) / max(float(temperature), 0.15)
    rids = np.asarray(race_ids).astype(str)

    if len(np.unique(rids)) == 1:
        n = len(z)
        target = min(3.0, float(n))
        if n <= 3:
            return np.full(n, 0.999, dtype=float)
        lo, hi = -12.0, 12.0
        for _ in range(26):
            mid = 0.5 * (lo + hi)
            s = float(np.sum(1.0 / (1.0 + np.exp(-np.clip(z + mid, -25.0, 25.0)))))
            if s < target:
                lo = mid
            else:
                hi = mid
        return 1.0 / (1.0 + np.exp(-np.clip(z + 0.5 * (lo + hi), -25.0, 25.0)))

    df_tmp = pd.DataFrame({"rid": rids})
    cnt = df_tmp.groupby("rid")["rid"].transform("count").to_numpy(dtype=float)
    target = np.minimum(3.0, cnt)
    lo = np.full(len(z), -12.0, dtype=float)
    hi = np.full(len(z), 12.0, dtype=float)
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        probs = 1.0 / (1.0 + np.exp(-np.clip(z + mid, -25.0, 25.0)))
        df_tmp["p"] = probs
        s_race = df_tmp.groupby("rid")["p"].transform("sum").to_numpy(dtype=float)
        lo = np.where(s_race < target, mid, lo)
        hi = np.where(s_race >= target, mid, hi)
    final_shift = 0.5 * (lo + hi)
    out = 1.0 / (1.0 + np.exp(-np.clip(z + final_shift, -25.0, 25.0)))
    return np.where(cnt <= 3.0, 0.999, out)


def fit_jockey_logit_weight(
    tree_raw_probs: np.ndarray,
    X_val_df: pd.DataFrame,
    y_val: np.ndarray,
    target_mode: str = "win",
) -> dict:
    rids = X_val_df["race_id"].astype(str).to_numpy()
    unique_rids = pd.unique(rids)
    fit_set = set(unique_rids[: max(1, len(unique_rids) // 2)])
    mask = np.isin(rids, list(fit_set))

    p_base = np.clip(tree_raw_probs[mask], 1e-6, 1.0 - 1e-6)
    base_logit = np.log(p_base / (1.0 - p_base))
    sub_df = X_val_df.iloc[np.where(mask)[0]]
    yt = y_val[mask]

    best_w = 0.0
    best_loss = 1e9
    for w in np.linspace(0.0, 4.5, 19):
        cfg = {
            "weight": float(w),
            "flat_cap": FLAT_JOCKEY_LOGIT_CAP,
            "hurdle_cap": HURDLE_JOCKEY_LOGIT_CAP,
        }
        adj = compute_bounded_jockey_logit_adj(sub_df, cfg, target_mode=target_mode)
        p_adj = np.clip(1.0 / (1.0 + np.exp(-np.clip(base_logit + adj, -20.0, 20.0))), 1e-7, 1.0 - 1e-7)
        loss = float(-np.mean(yt * np.log(p_adj) + (1.0 - yt) * np.log(1.0 - p_adj)))
        if loss < best_loss:
            best_loss = loss
            best_w = float(w)

    return {
        "weight": round(float(best_w), 4),
        "flat_cap": float(FLAT_JOCKEY_LOGIT_CAP),
        "hurdle_cap": float(HURDLE_JOCKEY_LOGIT_CAP),
    }


def fit_race_calibration(
    raw_probs: np.ndarray,
    y_true: np.ndarray,
    race_ids: np.ndarray | pd.Series,
) -> dict:
    rids = np.asarray(race_ids).astype(str)
    unique_rids = pd.unique(rids)
    fit_set = set(unique_rids[: max(1, len(unique_rids) // 2)])
    mask = np.isin(rids, list(fit_set))

    rp_fit = np.asarray(raw_probs, dtype=float)[mask]
    yt_fit = np.asarray(y_true, dtype=float)[mask]
    rid_fit = rids[mask]

    best_loss = 1e9
    best_t = 0.85
    best_a = 1.25

    for t in np.linspace(0.45, 1.35, 19):
        for a in (1.00, 1.15, 1.30, 1.45):
            cal = calibrate_race_probabilities(rp_fit, rid_fit, temperature=float(t), tail_alpha=float(a))
            cal_c = np.clip(cal, 1e-7, 1.0 - 1e-7)
            loss = float(-np.mean(yt_fit * np.log(cal_c) + (1.0 - yt_fit) * np.log(1.0 - cal_c)))
            if loss < best_loss:
                best_loss = loss
                best_t = float(t)
                best_a = float(a)

    for t in np.linspace(max(0.30, best_t - 0.08), min(1.50, best_t + 0.08), 17):
        for a in np.linspace(max(1.00, best_a - 0.12), min(1.80, best_a + 0.12), 7):
            cal = calibrate_race_probabilities(rp_fit, rid_fit, temperature=float(t), tail_alpha=float(a))
            cal_c = np.clip(cal, 1e-7, 1.0 - 1e-7)
            loss = float(-np.mean(yt_fit * np.log(cal_c) + (1.0 - yt_fit) * np.log(1.0 - cal_c)))
            if loss < best_loss:
                best_loss = loss
                best_t = float(t)
                best_a = float(a)

    return {"temperature": round(float(best_t), 4), "tail_alpha": round(float(best_a), 4)}


def fit_place_calibration(
    raw_probs: np.ndarray,
    y_true: np.ndarray,
    race_ids: np.ndarray | pd.Series,
) -> dict:
    rids = np.asarray(race_ids).astype(str)
    unique_rids = pd.unique(rids)
    fit_set = set(unique_rids[: max(1, len(unique_rids) // 2)])
    mask = np.isin(rids, list(fit_set))

    rp_fit = np.asarray(raw_probs, dtype=float)[mask]
    yt_fit = np.asarray(y_true, dtype=float)[mask]
    rid_fit = rids[mask]

    best_loss = 1e9
    best_t = 1.0
    for t in np.linspace(0.60, 1.60, 21):
        cal = calibrate_place_probabilities(rp_fit, rid_fit, temperature=float(t))
        cal_c = np.clip(cal, 1e-7, 1.0 - 1e-7)
        loss = float(-np.mean(yt_fit * np.log(cal_c) + (1.0 - yt_fit) * np.log(1.0 - cal_c)))
        if loss < best_loss:
            best_loss = loss
            best_t = float(t)

    return {"temperature": round(float(best_t), 4)}


def predict_calibrated_win_probs(race_df: pd.DataFrame, artifact: dict) -> np.ndarray:
    model = artifact["model"]
    f_cols = list(artifact["feature_cols"])
    cat_maps = artifact["category_maps"]
    cal_cfg = artifact.get("calibration") or {"temperature": 0.85, "tail_alpha": 1.25}

    feat_df, _ = create_features(race_df, category_maps=cat_maps, is_training=False)
    for col in f_cols:
        if col not in feat_df.columns:
            feat_df[col] = np.nan

    raw_probs = model.predict_proba(feat_df[f_cols])[:, 1]
    rids = race_df["race_id"].astype(str) if "race_id" in race_df.columns else np.repeat("SINGLE_RACE", len(race_df))
    return calibrate_race_probabilities(
        raw_probs=raw_probs,
        race_ids=rids,
        temperature=float(cal_cfg.get("temperature", 0.85)),
        tail_alpha=float(cal_cfg.get("tail_alpha", 1.25)),
    )


def predict_calibrated_place_probs(race_df: pd.DataFrame, artifact: dict) -> np.ndarray | None:
    place_model = artifact.get("place_model")
    if place_model is None:
        return None
    f_cols = list(artifact["feature_cols"])
    cat_maps = artifact["category_maps"]
    pl_cfg = artifact.get("place_calibration") or {"temperature": 1.0}

    feat_df, _ = create_features(race_df, category_maps=cat_maps, is_training=False)
    for col in f_cols:
        if col not in feat_df.columns:
            feat_df[col] = np.nan

    raw_probs = place_model.predict_proba(feat_df[f_cols])[:, 1]
    rids = race_df["race_id"].astype(str) if "race_id" in race_df.columns else np.repeat("SINGLE_RACE", len(race_df))
    return calibrate_place_probabilities(
        raw_probs=raw_probs,
        race_ids=rids,
        temperature=float(pl_cfg.get("temperature", 1.0)),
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

    df["target_win"] = (df["finish_rank"] == 1).astype(int)
    df["target_place"] = (df["finish_rank"] <= 3).astype(int)

    full_feat, _ = create_features(df, category_maps=None, is_training=True)

    unique_races = full_feat["race_id"].drop_duplicates().tolist()
    split_idx = int(len(unique_races) * 0.85)
    train_races = set(unique_races[:split_idx])
    val_races = set(unique_races[split_idx:])

    train_mask = full_feat["race_id"].isin(train_races)
    val_mask = full_feat["race_id"].isin(val_races)

    X_train = full_feat[train_mask].copy().reset_index(drop=True)
    X_val = full_feat[val_mask].copy().reset_index(drop=True)
    y_train_win = X_train["target_win"].to_numpy()
    y_val_win = X_val["target_win"].to_numpy()
    y_train_place = X_train["target_place"].to_numpy()
    y_val_place = X_val["target_place"].to_numpy()

    cat_maps = {"stats": build_entity_stats_artifact(df)}
    for col in CATEGORICAL_COLS:
        cats = sorted(str(x) for x in set(full_feat[col].astype(str).unique().tolist()) | {"UNKNOWN"})
        cat_maps[col] = cats
        X_train[col] = pd.Categorical(X_train[col].astype(str), categories=cats)
        X_val[col] = pd.Categorical(X_val[col].astype(str), categories=cats)
    cat_maps["jockey_id"] = sorted(str(x) for x in set(full_feat["jockey_clean"].unique().tolist()))
    cat_maps["trainer_id"] = sorted(str(x) for x in set(full_feat["trainer_clean"].unique().tolist()))

    lgbm_params = dict(
        objective="binary",
        n_estimators=1200,
        learning_rate=0.03,
        num_leaves=31,
        max_depth=6,
        min_child_samples=50,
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

    print("【1/2】単勝モデルを学習中（新馬戦・血統・ローテ・コース適性＋騎手バイアス排除）...")
    win_model = lgb.LGBMClassifier(**lgbm_params)
    win_model.fit(
        X_train[HORSE_FEATURE_COLS],
        y_train_win,
        eval_set=[(X_val[HORSE_FEATURE_COLS], y_val_win)],
        callbacks=[lgb.early_stopping(stopping_rounds=60, verbose=False)],
    )
    win_tree_val = win_model.predict_proba(X_val[HORSE_FEATURE_COLS])[:, 1]
    win_jockey_cfg = fit_jockey_logit_weight(win_tree_val, X_val, y_val_win, target_mode="win")
    win_adj = compute_bounded_jockey_logit_adj(X_val, win_jockey_cfg, target_mode="win")
    win_p_clip = np.clip(win_tree_val, 1e-6, 1.0 - 1e-6)
    win_raw_val = 1.0 / (1.0 + np.exp(-np.clip(np.log(win_p_clip / (1.0 - win_p_clip)) + win_adj, -20.0, 20.0)))

    win_auc = roc_auc_score(y_val_win, win_raw_val)
    win_cal = fit_race_calibration(win_raw_val, y_val_win, X_val["race_id"].to_numpy())

    print("【2/2】3着内モデルを学習中（3連複・ワイド・軸選定の精度強化）...")
    place_model = lgb.LGBMClassifier(**lgbm_params)
    place_model.fit(
        X_train[HORSE_FEATURE_COLS],
        y_train_place,
        eval_set=[(X_val[HORSE_FEATURE_COLS], y_val_place)],
        callbacks=[lgb.early_stopping(stopping_rounds=60, verbose=False)],
    )
    place_tree_val = place_model.predict_proba(X_val[HORSE_FEATURE_COLS])[:, 1]
    place_jockey_cfg = fit_jockey_logit_weight(place_tree_val, X_val, y_val_place, target_mode="place")
    place_adj = compute_bounded_jockey_logit_adj(X_val, place_jockey_cfg, target_mode="place")
    pl_p_clip = np.clip(place_tree_val, 1e-6, 1.0 - 1e-6)
    place_raw_val = 1.0 / (1.0 + np.exp(-np.clip(np.log(pl_p_clip / (1.0 - pl_p_clip)) + place_adj, -20.0, 20.0)))

    place_auc = roc_auc_score(y_val_place, place_raw_val)
    place_cal = fit_place_calibration(place_raw_val, y_val_place, X_val["race_id"].to_numpy())

    val_unique = pd.unique(X_val["race_id"])
    eval_rids = set(val_unique[len(val_unique) // 2 :])
    eval_mask = X_val["race_id"].isin(eval_rids).to_numpy()

    cal_win_val = calibrate_race_probabilities(
        win_raw_val, X_val["race_id"].to_numpy(),
        temperature=win_cal["temperature"], tail_alpha=win_cal["tail_alpha"],
    )
    cal_pl_val = calibrate_place_probabilities(
        place_raw_val, X_val["race_id"].to_numpy(),
        temperature=place_cal["temperature"],
    )
    ll_win = log_loss(y_val_win[eval_mask], np.clip(cal_win_val[eval_mask], 1e-7, 1.0 - 1e-7))
    ll_pl = log_loss(y_val_place[eval_mask], np.clip(cal_pl_val[eval_mask], 1e-7, 1.0 - 1e-7))

    print(f"検証結果（直近 {len(val_races):,} レース）:")
    print(f"  単勝モデル   ROC-AUC = {win_auc:.4f} | 後半LogLoss = {ll_win:.4f} | 騎手超過係数 = {win_jockey_cfg['weight']}")
    print(f"  3着内モデル  ROC-AUC = {place_auc:.4f} | 後半LogLoss = {ll_pl:.4f} | 騎手超過係数 = {place_jockey_cfg['weight']}")
    print(f"  キャリブレーション: 単勝(temp={win_cal['temperature']}, tail={win_cal['tail_alpha']}) / 3着内(temp={place_cal['temperature']})")

    win_booster_str = str(win_model.booster_.model_to_string())
    place_booster_str = str(place_model.booster_.model_to_string())

    os.makedirs("models", exist_ok=True)
    artifact = {
        "booster_str": win_booster_str,
        "place_booster_str": place_booster_str,
        "horse_feature_cols": [str(c) for c in HORSE_FEATURE_COLS],
        "feature_cols": [str(c) for c in FEATURE_COLS],
        "category_maps": cat_maps,
        "win_jockey_cfg": win_jockey_cfg,
        "place_jockey_cfg": place_jockey_cfg,
        "calibration": {
            "temperature": float(win_cal["temperature"]),
            "tail_alpha": float(win_cal["tail_alpha"]),
        },
        "place_calibration": {
            "temperature": float(place_cal["temperature"]),
        },
        "n_races": int(n_total_races),
    }
    out_path = os.path.join("models", "keiba_lgbm.pkl")
    joblib.dump(artifact, out_path, protocol=4)
    print(f"精度強化デュアルモデルを {out_path} に保存しました。")


if __name__ == "__main__":
    main()

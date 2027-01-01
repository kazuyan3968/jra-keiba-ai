from itertools import combinations
import numpy as np
import pandas as pd


def calculate_horse_place_probs(df: pd.DataFrame, prob_col: str = "win_prob") -> pd.DataFrame:
    """
    ハービル公式（Harville formula）により、各馬の1着率・2着内率・3着内率（%）を高速算出する。
    """
    out = df.copy()
    n = len(out)
    if n == 0:
        out["pred_win_pct"] = []
        out["pred_quinella_pct"] = []
        out["pred_place_pct"] = []
        return out

    p = np.clip(pd.to_numeric(out[prob_col], errors="coerce").fillna(1.0 / n).to_numpy(dtype=float), 1e-6, 1.0)
    p = p / p.sum()

    if n == 1:
        out["pred_win_pct"] = [100.0]
        out["pred_quinella_pct"] = [100.0]
        out["pred_place_pct"] = [100.0]
        return out

    inv_rem1 = 1.0 / np.maximum(1.0 - p, 1e-9)
    sum_all = float(np.sum(p * inv_rem1))
    p2 = p * (sum_all - p * inv_rem1)

    if n == 2:
        p3 = np.zeros(n, dtype=float)
    else:
        pj = p[:, None]
        pk = p[None, :]
        rem1 = np.maximum(1.0 - pj, 1e-9)
        rem2 = np.maximum(1.0 - pj - pk, 1e-9)
        scale = (pj * (pk / rem1)) / rem2
        np.fill_diagonal(scale, 0.0)
        total_scale = float(scale.sum())
        p3 = p * (total_scale - scale.sum(axis=1) - scale.sum(axis=0))

    win_pct = np.clip(p, 0.0, 1.0) * 100.0
    quin_pct = np.clip(p + p2, 0.0, 1.0) * 100.0
    place_pct = np.clip(p + p2 + p3, 0.0, 1.0) * 100.0

    out["pred_win_pct"] = np.round(win_pct, 2)
    out["pred_quinella_pct"] = np.round(quin_pct, 2)
    out["pred_place_pct"] = np.round(place_pct, 2)
    return out


def _build_odds_lookup(odds_df: pd.DataFrame | None, val_col: str) -> dict[str, float]:
    if odds_df is None or not isinstance(odds_df, pd.DataFrame) or odds_df.empty:
        return {}
    if "combination" not in odds_df.columns or val_col not in odds_df.columns:
        return {}
    lookup: dict[str, float] = {}
    for comb, val in zip(odds_df["combination"].astype(str), pd.to_numeric(odds_df[val_col], errors="coerce")):
        if pd.notna(val) and float(val) > 1.0:
            lookup[comb] = float(val)
    return lookup


def _payout_10yen(odds_val: float) -> int:
    """JRAの払戻金ルール（10円単位）に合わせて想定払戻額を算出する"""
    return int(round(float(odds_val) * 10.0)) * 10


def calculate_pair_probabilities(
    df: pd.DataFrame,
    prob_col: str = "win_prob",
    pair_odds_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """全馬ペアの馬連・ワイド的中率と期待値（EV）をベクトル演算で高速算出する"""
    cols = [
        "h1", "h2", "組み合わせ", "馬名ペア",
        "馬連オッズ", "馬連的中率(%)", "馬連期待値(EV)",
        "ワイドオッズ", "ワイド的中率(%)", "ワイド期待値(EV)",
        "想定払戻(円)",
    ]
    n = len(df)
    if n < 2:
        return pd.DataFrame(columns=cols)

    h_nums = df["horse_num"].astype(int).to_numpy()
    h_names = df["horse_name"].astype(str).to_numpy()
    odds = np.clip(pd.to_numeric(df["win_odds"], errors="coerce").fillna(25.0).to_numpy(dtype=float), 1.05, 500.0)
    p = np.clip(pd.to_numeric(df[prob_col], errors="coerce").fillna(1.0 / n).to_numpy(dtype=float), 1e-6, 1.0)
    p = p / p.sum()

    mkt_raw = 0.80 / odds
    mkt_p = mkt_raw / mkt_raw.sum()

    uma_lookup = _build_odds_lookup(pair_odds_df, "umaren_odds")
    wide_lookup = _build_odds_lookup(pair_odds_df, "wide_odds")

    idx_i, idx_j = np.triu_indices(n, k=1)
    valid = h_nums[idx_i] != h_nums[idx_j]
    idx_i, idx_j = idx_i[valid], idx_j[valid]
    if len(idx_i) == 0:
        return pd.DataFrame(columns=cols)

    swap = h_nums[idx_i] > h_nums[idx_j]
    ii = np.where(swap, idx_j, idx_i)
    jj = np.where(swap, idx_i, idx_j)

    pi = p[ii]
    pj = p[jj]
    rem_i = np.maximum(1.0 - pi, 1e-9)
    rem_j = np.maximum(1.0 - pj, 1e-9)
    p_uma = pi * (pj / rem_i) + pj * (pi / rem_j)

    p_wide = p_uma.copy()
    if n >= 3:
        pk = p[None, :]
        pi_c = pi[:, None]
        pj_c = pj[:, None]
        rem_ic = rem_i[:, None]
        rem_jc = rem_j[:, None]
        rem_kc = np.maximum(1.0 - pk, 1e-9)

        p_ikj = pi_c * (pk / rem_ic) * (pj_c / np.maximum(1.0 - pi_c - pk, 1e-9))
        p_jki = pj_c * (pk / rem_jc) * (pi_c / np.maximum(1.0 - pj_c - pk, 1e-9))
        p_kij = pk * (pi_c / rem_kc) * (pj_c / np.maximum(1.0 - pk - pi_c, 1e-9))
        p_kji = pk * (pj_c / rem_kc) * (pi_c / np.maximum(1.0 - pk - pj_c, 1e-9))

        k_idx = np.arange(n)[None, :]
        mask_k = (k_idx != ii[:, None]) & (k_idx != jj[:, None])
        p_wide += np.where(mask_k, p_ikj + p_jki + p_kij + p_kji, 0.0).sum(axis=1)

    q_i = mkt_p[ii]
    q_j = mkt_p[jj]
    q_uma = q_i * (q_j / np.maximum(1.0 - q_i, 1e-9)) + q_j * (q_i / np.maximum(1.0 - q_j, 1e-9))
    o_uma_est = np.clip(0.775 / np.maximum(q_uma, 1e-6), 1.5, 999.9)

    h1_arr = h_nums[ii]
    h2_arr = h_nums[jj]
    comb_keys = [f"{a:02d}-{b:02d}" for a, b in zip(h1_arr, h2_arr)]
    pair_names = [f"{h_names[a]} - {h_names[b]}" for a, b in zip(ii, jj)]

    if uma_lookup:
        o_uma = np.array([uma_lookup.get(ck, est) for ck, est in zip(comb_keys, o_uma_est)], dtype=float)
    else:
        o_uma = o_uma_est

    o_wide_est = np.clip(o_uma * 0.34, 1.1, 300.0)
    if wide_lookup:
        o_wide = np.array([wide_lookup.get(ck, est) for ck, est in zip(comb_keys, o_wide_est)], dtype=float)
    else:
        o_wide = o_wide_est

    ev_uma = p_uma * o_uma
    ev_wide = p_wide * o_wide

    return pd.DataFrame({
        "h1": h1_arr.astype(int),
        "h2": h2_arr.astype(int),
        "組み合わせ": comb_keys,
        "馬名ペア": pair_names,
        "馬連オッズ": np.round(o_uma, 1),
        "馬連的中率(%)": np.round(p_uma * 100.0, 2),
        "馬連期待値(EV)": np.round(ev_uma, 2),
        "ワイドオッズ": np.round(o_wide, 1),
        "ワイド的中率(%)": np.round(p_wide * 100.0, 2),
        "ワイド期待値(EV)": np.round(ev_wide, 2),
        "想定払戻(円)": (np.rint(o_wide * 10.0).astype(int) * 10),
    })


def calculate_exacta_probabilities(
    df: pd.DataFrame,
    prob_col: str = "win_prob",
    exacta_odds_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """全馬順列の馬単的中率と期待値（EV）をベクトル演算で高速算出する"""
    cols = [
        "h1", "h2", "組み合わせ", "馬名順列",
        "馬単オッズ", "馬単的中率(%)", "馬単期待値(EV)", "想定払戻(円)",
    ]
    n = len(df)
    if n < 2:
        return pd.DataFrame(columns=cols)

    h_nums = df["horse_num"].astype(int).to_numpy()
    h_names = df["horse_name"].astype(str).to_numpy()
    odds = np.clip(pd.to_numeric(df["win_odds"], errors="coerce").fillna(25.0).to_numpy(dtype=float), 1.05, 500.0)
    p = np.clip(pd.to_numeric(df[prob_col], errors="coerce").fillna(1.0 / n).to_numpy(dtype=float), 1e-6, 1.0)
    p = p / p.sum()

    mkt_raw = 0.80 / odds
    mkt_p = mkt_raw / mkt_raw.sum()
    ex_lookup = _build_odds_lookup(exacta_odds_df, "exacta_odds")

    ii = np.repeat(np.arange(n), n)
    jj = np.tile(np.arange(n), n)
    mask = (ii != jj) & (h_nums[ii] != h_nums[jj])
    ii, jj = ii[mask], jj[mask]
    if len(ii) == 0:
        return pd.DataFrame(columns=cols)

    p_ex = p[ii] * (p[jj] / np.maximum(1.0 - p[ii], 1e-9))
    q_ex = mkt_p[ii] * (mkt_p[jj] / np.maximum(1.0 - mkt_p[ii], 1e-9))
    o_ex_est = np.clip(0.75 / np.maximum(q_ex, 1e-6), 2.0, 2000.0)

    h1_arr = h_nums[ii]
    h2_arr = h_nums[jj]
    comb_keys = [f"{a:02d}→{b:02d}" for a, b in zip(h1_arr, h2_arr)]
    perm_names = [f"{h_names[a]} → {h_names[b]}" for a, b in zip(ii, jj)]

    if ex_lookup:
        o_ex = np.array([ex_lookup.get(ck, est) for ck, est in zip(comb_keys, o_ex_est)], dtype=float)
    else:
        o_ex = o_ex_est

    return pd.DataFrame({
        "h1": h1_arr.astype(int),
        "h2": h2_arr.astype(int),
        "組み合わせ": comb_keys,
        "馬名順列": perm_names,
        "馬単オッズ": np.round(o_ex, 1),
        "馬単的中率(%)": np.round(p_ex * 100.0, 2),
        "馬単期待値(EV)": np.round(p_ex * o_ex, 2),
        "想定払戻(円)": (np.rint(o_ex * 10.0).astype(int) * 10),
    })


def calculate_trio_probabilities(
    df: pd.DataFrame,
    prob_col: str = "win_prob",
    trio_odds_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """全3頭組み合わせの三連複的中率と期待値（EV）をベクトル演算で高速算出する"""
    cols = [
        "h1", "h2", "h3", "組み合わせ", "馬名トリオ",
        "三連複オッズ", "三連複的中率(%)", "三連複期待値(EV)", "想定払戻(円)",
    ]
    n = len(df)
    if n < 3:
        return pd.DataFrame(columns=cols)

    h_nums = df["horse_num"].astype(int).to_numpy()
    h_names = df["horse_name"].astype(str).to_numpy()
    odds = np.clip(pd.to_numeric(df["win_odds"], errors="coerce").fillna(25.0).to_numpy(dtype=float), 1.05, 500.0)
    p = np.clip(pd.to_numeric(df[prob_col], errors="coerce").fillna(1.0 / n).to_numpy(dtype=float), 1e-6, 1.0)
    p = p / p.sum()

    mkt_raw = 0.80 / odds
    mkt_p = mkt_raw / mkt_raw.sum()
    trio_lookup = _build_odds_lookup(trio_odds_df, "trio_odds")

    order = np.argsort(h_nums, kind="mergesort")
    triples = np.array(list(combinations(order, 3)), dtype=int)
    i1, i2, i3 = triples[:, 0], triples[:, 1], triples[:, 2]
    h1_arr, h2_arr, h3_arr = h_nums[i1], h_nums[i2], h_nums[i3]
    valid = (h1_arr != h2_arr) & (h2_arr != h3_arr)
    i1, i2, i3 = i1[valid], i2[valid], i3[valid]
    h1_arr, h2_arr, h3_arr = h1_arr[valid], h2_arr[valid], h3_arr[valid]
    if len(i1) == 0:
        return pd.DataFrame(columns=cols)

    def _harv_trio(prob_vec, a_idx, b_idx, c_idx):
        pa, pb, pc = prob_vec[a_idx], prob_vec[b_idx], prob_vec[c_idx]
        ra = np.maximum(1.0 - pa, 1e-9)
        rb = np.maximum(1.0 - pb, 1e-9)
        rc = np.maximum(1.0 - pc, 1e-9)
        rab = np.maximum(1.0 - pa - pb, 1e-9)
        rac = np.maximum(1.0 - pa - pc, 1e-9)
        rbc = np.maximum(1.0 - pb - pc, 1e-9)
        return (
            pa * (pb / ra) * (pc / rab)
            + pa * (pc / ra) * (pb / rac)
            + pb * (pa / rb) * (pc / rab)
            + pb * (pc / rb) * (pa / rbc)
            + pc * (pa / rc) * (pb / rac)
            + pc * (pb / rc) * (pa / rbc)
        )

    p_trio = _harv_trio(p, i1, i2, i3)
    q_trio = _harv_trio(mkt_p, i1, i2, i3)
    o_trio_est = np.clip(0.75 / np.maximum(q_trio, 1e-6), 2.0, 5000.0)

    comb_keys = [f"{a:02d}-{b:02d}-{c:02d}" for a, b, c in zip(h1_arr, h2_arr, h3_arr)]
    trio_names = [f"{h_names[a]} - {h_names[b]} - {h_names[c]}" for a, b, c in zip(i1, i2, i3)]

    if trio_lookup:
        o_trio = np.array([trio_lookup.get(ck, est) for ck, est in zip(comb_keys, o_trio_est)], dtype=float)
    else:
        o_trio = o_trio_est

    return pd.DataFrame({
        "h1": h1_arr.astype(int),
        "h2": h2_arr.astype(int),
        "h3": h3_arr.astype(int),
        "組み合わせ": comb_keys,
        "馬名トリオ": trio_names,
        "三連複オッズ": np.round(o_trio, 1),
        "三連複的中率(%)": np.round(p_trio * 100.0, 2),
        "三連複期待値(EV)": np.round(p_trio * o_trio, 2),
        "想定払戻(円)": (np.rint(o_trio * 10.0).astype(int) * 10),
    })


def build_budget_mode_tickets(
    horses_df: pd.DataFrame,
    pairs_df: pd.DataFrame,
    exacta_df: pd.DataFrame,
    trio_df: pd.DataFrame,
    exclude_fav1: bool = False,
    style_mode: str = "balanced",
    max_axis_odds: float = 20.0,
) -> dict:
    """
    300円 / 500円 / 2000円の各買い目モードを自動構築する。
    ・500円モード：3連複フォーメーション 1頭(◎) - 2頭(○▲) - 4頭(○▲△☆) ＝ 計5点
    ・大穴EVの過大評価を防ぐため、相手選定時のEV評価に上限キャップと3着内率足切りを適用。
    ・想定払戻はすべてJRA仕様の10円単位に丸める。
    """
    df_h = horses_df.copy()
    df_h["horse_num"] = df_h["horse_num"].astype(int)
    df_h = df_h.drop_duplicates(subset=["horse_num"]).reset_index(drop=True)
    df_h["win_ev"] = (df_h["pred_win_pct"] / 100.0) * df_h["win_odds"]

    fav1_num = None
    if exclude_fav1 and not df_h.empty:
        fav1_num = int(df_h.sort_values("win_odds", ascending=True).iloc[0]["horse_num"])

    cand_h = df_h[df_h["horse_num"] != fav1_num].copy() if fav1_num is not None else df_h.copy()
    if len(cand_h) < 3:
        cand_h = df_h.copy()

    cand_h = cand_h.sort_values(["pred_place_pct", "pred_win_pct"], ascending=[False, False]).reset_index(drop=True)

    # --- 1. フォーメーション各枠の選定（◎ / ○▲ / △☆） ---
    safe_c1 = cand_h[cand_h["win_odds"] <= float(max_axis_odds)].copy()
    if safe_c1.empty:
        safe_c1 = cand_h[cand_h["win_odds"] <= 50.0].copy()
    if safe_c1.empty:
        safe_c1 = cand_h.copy()

    if "is_first_hurdle" in safe_c1.columns:
        non_first_h = safe_c1[pd.to_numeric(safe_c1["is_first_hurdle"], errors="coerce").fillna(0.0) < 0.5]
        if not non_first_h.empty:
            safe_c1 = non_first_h.copy()

    safe_c1_sorted = safe_c1.sort_values(["pred_place_pct", "pred_win_pct"], ascending=[False, False]).reset_index(drop=True)
    if style_mode == "solid":
        col1_nums = safe_c1_sorted["horse_num"].head(1).astype(int).tolist()
    elif style_mode == "upset":
        safe_c1_sorted["_c1_sc"] = (
            (safe_c1_sorted["pred_place_pct"].clip(1.0, 95.0) ** 0.80)
            * (safe_c1_sorted["win_ev"].clip(0.45, 1.80) ** 0.55)
        )
        col1_nums = safe_c1_sorted.sort_values(["_c1_sc", "pred_place_pct"], ascending=[False, False])["horse_num"].head(1).astype(int).tolist()
    else:
        top_row = safe_c1_sorted.iloc[0]
        is_iron_clad = (
            float(top_row["pred_place_pct"]) >= 62.0
            and float(top_row["win_odds"]) <= 2.2
            and float(top_row["win_ev"]) >= 0.72
        )
        if is_iron_clad:
            col1_nums = [int(top_row["horse_num"])]
        else:
            top_pl_val = float(top_row["pred_place_pct"])
            c1_odds_cap = min(float(max_axis_odds), 15.0)
            c1_pool = safe_c1_sorted[
                (safe_c1_sorted["win_odds"] <= c1_odds_cap)
                & (safe_c1_sorted["pred_place_pct"] >= max(28.0, top_pl_val - 14.0))
            ].copy()
            if c1_pool.empty:
                c1_pool = safe_c1_sorted.head(3).copy()
            c1_pool["_c1_sc"] = (
                (c1_pool["pred_place_pct"].clip(1.0, 95.0) ** 0.88)
                * (c1_pool["win_ev"].clip(0.55, 1.45) ** 0.48)
            )
            col1_nums = c1_pool.sort_values(["_c1_sc", "pred_place_pct"], ascending=[False, False])["horse_num"].head(1).astype(int).tolist()

    # 2列目（○・▲）：実力（3着内率）最優先で上位2頭を選定（大穴EVの割り込みを防止）
    rem_for_c2 = cand_h[~cand_h["horse_num"].isin(col1_nums)].copy()
    c2_max_odds = 20.0 if style_mode == "solid" else (50.0 if style_mode == "upset" else 30.0)
    c2_pool = rem_for_c2[rem_for_c2["win_odds"] <= c2_max_odds].copy()
    if len(c2_pool) < 2:
        c2_pool = rem_for_c2.copy()

    pl2 = c2_pool["pred_place_pct"].clip(1.0, 95.0)
    if style_mode == "solid":
        c2_pool["_c2_sc"] = pl2
    elif style_mode == "upset":
        ev2 = c2_pool["win_ev"].clip(0.45, 1.65)
        c2_pool["_c2_sc"] = (pl2 ** 0.80) * (ev2 ** 0.45)
    else:
        ev2 = c2_pool["win_ev"].clip(0.50, 1.30)
        c2_pool["_c2_sc"] = (pl2 ** 1.00) * (ev2 ** 0.15)

    col2_nums = (
        c2_pool.sort_values(["_c2_sc", "pred_place_pct"], ascending=[False, False])["horse_num"]
        .head(2)
        .astype(int)
        .tolist()
    )

    # 3列目追加枠（△堅実枠1頭 ＋ ☆妙味枠1頭）
    used_c12 = set(col1_nums) | set(col2_nums)
    rem_for_c3 = cand_h[~cand_h["horse_num"].isin(used_c12)].copy()

    extra_c3_nums: list[int] = []
    if not rem_for_c3.empty:
        solid_pick = int(rem_for_c3.sort_values(["pred_place_pct", "pred_win_pct"], ascending=[False, False]).iloc[0]["horse_num"])
        extra_c3_nums.append(solid_pick)

        rem_star = rem_for_c3[rem_for_c3["horse_num"] != solid_pick].copy()
        if not rem_star.empty:
            if style_mode == "solid":
                rem_star["_star_sc"] = rem_star["pred_place_pct"]
                star_pool = rem_star
            else:
                star_min_place = 14.0 if style_mode == "upset" else 18.0
                star_ev_cap = 1.80 if style_mode == "upset" else 1.50
                star_max_odds = 70.0 if style_mode == "upset" else 40.0
                viable_star = rem_star[
                    (rem_star["pred_place_pct"] >= star_min_place)
                    & (rem_star["win_odds"] <= star_max_odds)
                ].copy()
                if viable_star.empty:
                    viable_star = rem_star[rem_star["pred_place_pct"] >= star_min_place].copy()
                star_pool = viable_star if not viable_star.empty else rem_star.copy()
                star_pool["_star_sc"] = (
                    (star_pool["pred_place_pct"].clip(1.0, 95.0) ** 0.75)
                    * (star_pool["win_ev"].clip(0.35, star_ev_cap) ** 0.55)
                )
            star_pick = int(star_pool.sort_values(["_star_sc", "pred_place_pct"], ascending=[False, False]).iloc[0]["horse_num"])
            extra_c3_nums.append(star_pick)

    col3_nums = col2_nums + extra_c3_nums

    # 500円モード：3連複フォーメーション（1-2-4 ＝ 最大5点）を高速抽出
    target_trio_keys: set[str] = set()
    if len(col1_nums) == 1:
        a = col1_nums[0]
        for b in col2_nums:
            for c in col3_nums:
                if len({a, b, c}) == 3:
                    t1, t2, t3 = sorted((a, b, c))
                    target_trio_keys.add(f"{t1:02d}-{t2:02d}-{t3:02d}")

    if target_trio_keys and not trio_df.empty and "組み合わせ" in trio_df.columns:
        df_500 = trio_df[trio_df["組み合わせ"].isin(target_trio_keys)].copy()
        if not df_500.empty:
            df_500["券種"] = "三連複"
            df_500["購入額(円)"] = 100
            df_500 = df_500.sort_values("三連複期待値(EV)", ascending=False).reset_index(drop=True)
        else:
            df_500 = pd.DataFrame(columns=["券種", "組み合わせ", "馬名トリオ", "三連複オッズ", "三連複的中率(%)", "三連複期待値(EV)", "購入額(円)", "想定払戻(円)"])
    else:
        df_500 = pd.DataFrame(columns=["券種", "組み合わせ", "馬名トリオ", "三連複オッズ", "三連複的中率(%)", "三連複期待値(EV)", "購入額(円)", "想定払戻(円)"])

    axis_nums = col1_nums
    followers_nums = col3_nums

    # --- 2. 300円モード：全券種から厳選3点 ---
    pool_rows = []
    if not pairs_df.empty or not exacta_df.empty or not trio_df.empty:
        for r in cand_h.head(6).itertuples(index=False):
            pool_rows.append({
                "券種": "単勝",
                "組み合わせ": f"{int(r.horse_num):02d}",
                "対象馬名": str(r.horse_name),
                "オッズ": round(float(r.win_odds), 1),
                "的中率(%)": round(float(r.pred_win_pct), 2),
                "期待値(EV)": round(float(r.win_ev), 2),
                "購入額(円)": 100,
                "想定払戻(円)": _payout_10yen(float(r.win_odds)),
            })

    if not pairs_df.empty:
        p_filt = pairs_df if fav1_num is None else pairs_df[(pairs_df["h1"] != fav1_num) & (pairs_df["h2"] != fav1_num)]
        for _, r in p_filt.sort_values("ワイド期待値(EV)", ascending=False).head(10).iterrows():
            pool_rows.append({
                "券種": "ワイド",
                "組み合わせ": str(r["組み合わせ"]),
                "対象馬名": str(r["馬名ペア"]),
                "オッズ": float(r["ワイドオッズ"]),
                "的中率(%)": float(r["ワイド的中率(%)"]),
                "期待値(EV)": float(r["ワイド期待値(EV)"]),
                "購入額(円)": 100,
                "想定払戻(円)": _payout_10yen(float(r["ワイドオッズ"])),
            })
        for _, r in p_filt.sort_values("馬連期待値(EV)", ascending=False).head(10).iterrows():
            pool_rows.append({
                "券種": "馬連",
                "組み合わせ": str(r["組み合わせ"]),
                "対象馬名": str(r["馬名ペア"]),
                "オッズ": float(r["馬連オッズ"]),
                "的中率(%)": float(r["馬連的中率(%)"]),
                "期待値(EV)": float(r["馬連期待値(EV)"]),
                "購入額(円)": 100,
                "想定払戻(円)": _payout_10yen(float(r["馬連オッズ"])),
            })

    if not df_500.empty:
        for _, r in df_500.head(5).iterrows():
            pool_rows.append({
                "券種": "三連複",
                "組み合わせ": str(r["組み合わせ"]),
                "対象馬名": str(r["馬名トリオ"]),
                "オッズ": float(r["三連複オッズ"]),
                "的中率(%)": float(r["三連複的中率(%)"]),
                "期待値(EV)": float(r["三連複期待値(EV)"]),
                "購入額(円)": 100,
                "想定払戻(円)": int(r["想定払戻(円)"]),
            })

    pool_df = pd.DataFrame(pool_rows)
    if not pool_df.empty:
        if style_mode == "solid":
            pool_df["_rank_sc"] = (pool_df["的中率(%)"].clip(0.5, 95.0) ** 1.1) * (pool_df["期待値(EV)"].clip(0.3, 2.0) ** 0.35)
        elif style_mode == "upset":
            pool_df["_rank_sc"] = (pool_df["的中率(%)"].clip(0.5, 95.0) ** 0.50) * (pool_df["期待値(EV)"].clip(0.3, 2.5) ** 1.05)
        else:
            pool_df["_rank_sc"] = (pool_df["的中率(%)"].clip(0.5, 95.0) ** 0.80) * (pool_df["期待値(EV)"].clip(0.3, 2.0) ** 0.65)
        df_300 = pool_df.sort_values("_rank_sc", ascending=False).head(3).drop(columns=["_rank_sc"]).reset_index(drop=True)
    else:
        df_300 = pd.DataFrame(columns=["券種", "組み合わせ", "対象馬名", "オッズ", "的中率(%)", "期待値(EV)", "購入額(円)", "想定払戻(円)"])

    # --- 3. 2000円モード：3連複フォーメーション5点 + 馬単4頭BOX(12点) + ワイド3頭BOX(3点) ---
    exacta_box_nums = (col1_nums + col3_nums)[:4]
    wide_box_nums = (col1_nums + col2_nums)[:3]
    ex_box_set = set(exacta_box_nums)
    wd_box_set = set(wide_box_nums)

    if not exacta_df.empty and len(ex_box_set) >= 2:
        df_ex_2000 = exacta_df[exacta_df["h1"].isin(ex_box_set) & exacta_df["h2"].isin(ex_box_set)].copy()
        df_ex_2000["購入額(円)"] = 100
        df_ex_2000 = df_ex_2000.sort_values("馬単期待値(EV)", ascending=False).reset_index(drop=True)
    else:
        df_ex_2000 = pd.DataFrame(columns=["組み合わせ", "馬名順列", "馬単オッズ", "馬単的中率(%)", "馬単期待値(EV)", "購入額(円)", "想定払戻(円)"])

    if not pairs_df.empty and len(wd_box_set) >= 2:
        df_wd_2000 = pairs_df[pairs_df["h1"].isin(wd_box_set) & pairs_df["h2"].isin(wd_box_set)].copy()
        df_wd_2000["購入額(円)"] = 100
        df_wd_2000["想定払戻(円)"] = df_wd_2000["ワイドオッズ"].map(_payout_10yen)
        df_wd_2000 = df_wd_2000.sort_values("ワイド期待値(EV)", ascending=False).reset_index(drop=True)
    else:
        df_wd_2000 = pd.DataFrame(columns=["組み合わせ", "馬名ペア", "ワイドオッズ", "ワイド的中率(%)", "ワイド期待値(EV)", "購入額(円)", "想定払戻(円)"])

    total_2000 = (len(df_500) + len(df_ex_2000) + len(df_wd_2000)) * 100

    return {
        "mode_300": {
            "tickets_df": df_300,
            "total_cost": int(len(df_300) * 100),
        },
        "mode_500": {
            "col1": col1_nums,
            "col2": col2_nums,
            "col3": col3_nums,
            "axis": axis_nums,
            "followers": followers_nums,
            "tickets_df": df_500,
            "total_cost": int(len(df_500) * 100),
        },
        "mode_2000": {
            "trio_col1": col1_nums,
            "trio_col2": col2_nums,
            "trio_col3": col3_nums,
            "trio_axis": axis_nums,
            "trio_followers": followers_nums,
            "exacta_box": exacta_box_nums,
            "wide_box": wide_box_nums,
            "trio_df": df_500,
            "exacta_df": df_ex_2000,
            "wide_df": df_wd_2000,
            "total_cost": int(total_2000),
        },
    }


def build_trio_strategies(
    trio_df: pd.DataFrame,
    horses_df: pd.DataFrame,
    ev_threshold: float = 1.15,
    min_prob_pct: float = 0.4,
    max_single_tickets: int = 10,
    max_followers: int = 6,
    exclude_fav1: bool = False,
) -> dict:
    """後方互換用の三連複フォーメーション構築関数"""
    df_h = horses_df.copy()
    df_h["horse_num"] = df_h["horse_num"].astype(int)
    df_h = df_h.drop_duplicates(subset=["horse_num"]).sort_values("pred_place_pct", ascending=False)
    if exclude_fav1 and len(df_h) > 3:
        fav1 = int(df_h.sort_values("win_odds", ascending=True).iloc[0]["horse_num"])
        df_h = df_h[df_h["horse_num"] != fav1]

    col1 = df_h["horse_num"].head(2).astype(int).tolist()
    col2 = df_h["horse_num"].head(4).astype(int).tolist()
    col3 = df_h["horse_num"].head(max(6, max_followers)).astype(int).tolist()

    if trio_df.empty:
        return {"formation": {"col1": col1, "col2": col2, "col3": col3, "tickets_df": trio_df}}

    c1, c2, c3 = set(col1), set(col2), set(col3)
    in_c1 = trio_df["h1"].isin(c1) | trio_df["h2"].isin(c1) | trio_df["h3"].isin(c1)
    cnt_c2 = trio_df["h1"].isin(c2).astype(int) + trio_df["h2"].isin(c2).astype(int) + trio_df["h3"].isin(c2).astype(int)
    in_c3 = trio_df["h1"].isin(c3) & trio_df["h2"].isin(c3) & trio_df["h3"].isin(c3)
    mask = in_c1 & (cnt_c2 >= 2) & in_c3
    form_df = trio_df[mask & (trio_df["三連複期待値(EV)"] >= ev_threshold) & (trio_df["三連複的中率(%)"] >= min_prob_pct)]
    form_df = form_df.sort_values("三連複期待値(EV)", ascending=False).head(max_single_tickets).reset_index(drop=True)
    return {"formation": {"col1": col1, "col2": col2, "col3": col3, "tickets_df": form_df}}

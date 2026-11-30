import itertools
import numpy as np
import pandas as pd


def calculate_horse_place_probs(df: pd.DataFrame, prob_col: str = "win_prob") -> pd.DataFrame:
    """
    ハービル公式（Harville formula）により、各馬の
    ・勝率 (pred_win_pct)
    ・2着内率 (pred_quinella_pct)
    ・3着内率 (pred_place_pct)
    を算出してDataFrameに追加して返す。
    """
    res = df.copy().reset_index(drop=True)
    p = np.clip(res[prob_col].to_numpy(dtype=float), 1e-6, 1.0)
    p = p / p.sum()
    n = len(p)

    p2 = np.zeros(n, dtype=float)
    for i in range(n):
        denom = np.maximum(1.0 - p, 1e-9)
        terms = p * (p[i] / denom)
        terms[i] = 0.0
        p2[i] = float(terms.sum())

    p3 = np.zeros(n, dtype=float)
    if n >= 3:
        for j in range(n):
            pj = p[j]
            rem1 = max(1.0 - pj, 1e-9)
            for k in range(n):
                if k == j:
                    continue
                pk = p[k]
                p_jk = pj * (pk / rem1)
                rem2 = max(1.0 - pj - pk, 1e-9)
                contrib = p_jk * (p / rem2)
                contrib[j] = 0.0
                contrib[k] = 0.0
                p3 += contrib

    quinella = np.clip(p + p2, 0.0, 1.0)
    place = np.clip(p + p2 + p3, 0.0, 1.0)

    res["pred_win_pct"] = (p * 100.0).round(2)
    res["pred_quinella_pct"] = (quinella * 100.0).round(2)
    res["pred_place_pct"] = (place * 100.0).round(2)
    return res


def calculate_pair_probabilities(
    df: pd.DataFrame,
    prob_col: str = "win_prob",
    pair_odds_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    全組み合わせの馬連・ワイド的中確率と期待値(EV)を算出する。
    pair_odds_df が無い場合は単勝オッズから市場勝率を逆算して理論オッズを補完する。
    """
    horses = df.reset_index(drop=True)
    nums = horses["horse_num"].astype(int).to_numpy()
    names = horses["horse_name"].astype(str).to_numpy()
    p = np.clip(horses[prob_col].to_numpy(dtype=float), 1e-6, 1.0)
    p = p / p.sum()

    mkt_raw = 0.80 / np.clip(horses["win_odds"].to_numpy(dtype=float), 1.1, 500.0)
    q = mkt_raw / mkt_raw.sum()
    n = len(p)

    umaren_map: dict[tuple[int, int], float] = {}
    wide_map: dict[tuple[int, int], float] = {}
    if pair_odds_df is not None and not pair_odds_df.empty:
        for _, r in pair_odds_df.iterrows():
            h1, h2 = int(r["horse_num_1"]), int(r["horse_num_2"])
            key = (min(h1, h2), max(h1, h2))
            if "umaren_odds" in pair_odds_df.columns and pd.notna(r.get("umaren_odds")):
                umaren_map[key] = float(r["umaren_odds"])
            if "wide_odds" in pair_odds_df.columns and pd.notna(r.get("wide_odds")):
                wide_map[key] = float(r["wide_odds"])

    wide_prob = np.zeros((n, n), dtype=float)
    wide_mkt = np.zeros((n, n), dtype=float)
    if n >= 3:
        for a in range(n):
            pa, qa = p[a], q[a]
            ra1, rqa1 = max(1.0 - pa, 1e-9), max(1.0 - qa, 1e-9)
            for b in range(n):
                if b == a:
                    continue
                pb, qb = p[b], q[b]
                p_ab = pa * (pb / ra1)
                q_ab = qa * (qb / rqa1)
                ra2, rqa2 = max(1.0 - pa - pb, 1e-9), max(1.0 - qa - qb, 1e-9)
                for c in range(n):
                    if c == a or c == b:
                        continue
                    prob_abc = p_ab * (p[c] / ra2)
                    mkt_abc = q_ab * (q[c] / rqa2)
                    i1, i2 = (a, b) if a < b else (b, a)
                    wide_prob[i1, i2] += prob_abc
                    wide_mkt[i1, i2] += mkt_abc
                    i1, i2 = (a, c) if a < c else (c, a)
                    wide_prob[i1, i2] += prob_abc
                    wide_mkt[i1, i2] += mkt_abc
                    i1, i2 = (b, c) if b < c else (c, b)
                    wide_prob[i1, i2] += prob_abc
                    wide_mkt[i1, i2] += mkt_abc

    rows = []
    for i in range(n):
        for j in range(i + 1, n):
            h1, h2 = (nums[i], nums[j]) if nums[i] < nums[j] else (nums[j], nums[i])
            nm1, nm2 = (names[i], names[j]) if nums[i] < nums[j] else (names[j], names[i])
            key = (int(h1), int(h2))

            p_umaren = p[i] * (p[j] / max(1.0 - p[i], 1e-9)) + p[j] * (p[i] / max(1.0 - p[j], 1e-9))
            q_umaren = q[i] * (q[j] / max(1.0 - q[i], 1e-9)) + q[j] * (q[i] / max(1.0 - q[j], 1e-9))

            p_wide = wide_prob[i, j] if n >= 3 else p_umaren
            q_wide = wide_mkt[i, j] if n >= 3 else q_umaren

            u_odds = umaren_map.get(key, float(np.clip(0.775 / max(q_umaren, 1e-5), 1.2, 999.9)))
            w_odds = wide_map.get(key, float(np.clip(0.775 / max(q_wide, 1e-5), 1.1, 300.0)))

            rows.append({
                "horse_num_1": h1,
                "horse_num_2": h2,
                "組み合わせ": f"{h1:02d}-{h2:02d}",
                "馬名ペア": f"{nm1} - {nm2}",
                "馬連オッズ": round(u_odds, 1),
                "馬連的中率(%)": round(p_umaren * 100.0, 3),
                "馬連期待値(EV)": round(p_umaren * u_odds, 3),
                "ワイドオッズ": round(w_odds, 1),
                "ワイド的中率(%)": round(p_wide * 100.0, 3),
                "ワイド期待値(EV)": round(p_wide * w_odds, 3),
            })

    return pd.DataFrame(rows)


def calculate_exacta_probabilities(
    df: pd.DataFrame,
    prob_col: str = "win_prob",
    exacta_odds_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """全順列の馬単的中確率と期待値(EV)を算出する。"""
    horses = df.reset_index(drop=True)
    nums = horses["horse_num"].astype(int).to_numpy()
    names = horses["horse_name"].astype(str).to_numpy()
    p = np.clip(horses[prob_col].to_numpy(dtype=float), 1e-6, 1.0)
    p = p / p.sum()

    mkt_raw = 0.80 / np.clip(horses["win_odds"].to_numpy(dtype=float), 1.1, 500.0)
    q = mkt_raw / mkt_raw.sum()
    n = len(p)

    ex_map: dict[tuple[int, int], float] = {}
    if exacta_odds_df is not None and not exacta_odds_df.empty:
        for _, r in exacta_odds_df.iterrows():
            if pd.notna(r.get("exacta_odds")):
                ex_map[(int(r["horse_num_1"]), int(r["horse_num_2"]))] = float(r["exacta_odds"])

    rows = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            h1, h2 = int(nums[i]), int(nums[j])
            p_ex = p[i] * (p[j] / max(1.0 - p[i], 1e-9))
            q_ex = q[i] * (q[j] / max(1.0 - q[i], 1e-9))
            e_odds = ex_map.get((h1, h2), float(np.clip(0.75 / max(q_ex, 1e-5), 1.5, 1999.9)))
            rows.append({
                "horse_num_1": h1,
                "horse_num_2": h2,
                "組み合わせ": f"{h1:02d}→{h2:02d}",
                "馬名順列": f"{names[i]} → {names[j]}",
                "馬単オッズ": round(e_odds, 1),
                "馬単的中率(%)": round(p_ex * 100.0, 3),
                "馬単期待値(EV)": round(p_ex * e_odds, 3),
            })

    return pd.DataFrame(rows)


def calculate_trio_probabilities(
    df: pd.DataFrame,
    prob_col: str = "win_prob",
    trio_odds_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """全組み合わせの三連複的中確率と期待値(EV)を算出する。"""
    horses = df.reset_index(drop=True)
    nums = horses["horse_num"].astype(int).to_numpy()
    names = horses["horse_name"].astype(str).to_numpy()
    p = np.clip(horses[prob_col].to_numpy(dtype=float), 1e-6, 1.0)
    p = p / p.sum()

    mkt_raw = 0.80 / np.clip(horses["win_odds"].to_numpy(dtype=float), 1.1, 500.0)
    q = mkt_raw / mkt_raw.sum()
    n = len(p)

    trio_map: dict[tuple[int, int, int], float] = {}
    if trio_odds_df is not None and not trio_odds_df.empty:
        for _, r in trio_odds_df.iterrows():
            if pd.notna(r.get("trio_odds")):
                k = tuple(sorted([int(r["horse_num_1"]), int(r["horse_num_2"]), int(r["horse_num_3"])]))
                trio_map[k] = float(r["trio_odds"])

    def _trio_prob(vec: np.ndarray, a: int, b: int, c: int) -> float:
        tot = 0.0
        for x, y, z in itertools.permutations((a, b, c)):
            px, py, pz = vec[x], vec[y], vec[z]
            tot += px * (py / max(1.0 - px, 1e-9)) * (pz / max(1.0 - px - py, 1e-9))
        return tot

    rows = []
    for i, j, k in itertools.combinations(range(n), 3):
        ordered = sorted([(int(nums[i]), names[i]), (int(nums[j]), names[j]), (int(nums[k]), names[k])], key=lambda x: x[0])
        h1, h2, h3 = ordered[0][0], ordered[1][0], ordered[2][0]
        nm_str = f"{ordered[0][1]} - {ordered[1][1]} - {ordered[2][1]}"

        p_trio = _trio_prob(p, i, j, k)
        q_trio = _trio_prob(q, i, j, k)
        t_odds = trio_map.get((h1, h2, h3), float(np.clip(0.75 / max(q_trio, 1e-6), 2.0, 9999.9)))

        rows.append({
            "horse_num_1": h1,
            "horse_num_2": h2,
            "horse_num_3": h3,
            "組み合わせ": f"{h1:02d}-{h2:02d}-{h3:02d}",
            "馬名トリオ": nm_str,
            "三連複オッズ": round(t_odds, 1),
            "三連複的中率(%)": round(p_trio * 100.0, 3),
            "三連複期待値(EV)": round(p_trio * t_odds, 3),
        })

    return pd.DataFrame(rows)


def _score_tickets(prob_pct: pd.Series, ev: pd.Series, style_mode: str) -> pd.Series:
    """スタイルに応じた総合評価スコア（EV暴走を防ぐためEV上限キャップを適用）"""
    p_s = np.clip(prob_pct.to_numpy(dtype=float), 0.01, 100.0)
    ev_capped = np.clip(ev.to_numpy(dtype=float), 0.1, 3.2)
    if style_mode == "solid":
        return pd.Series((p_s ** 1.15) * (ev_capped ** 0.45), index=prob_pct.index)
    if style_mode == "upset":
        return pd.Series((p_s ** 0.50) * (ev_capped ** 1.25), index=prob_pct.index)
    return pd.Series((p_s ** 0.78) * (ev_capped ** 0.85), index=prob_pct.index)


def _pick_safe_axis1(pool_df: pd.DataFrame, max_odds: float = 30.0) -> int:
    """
    軸1頭目の安全選定：単勝 max_odds（初期30倍）以内 → 50倍以内 → 最上位の順で
    AI勝率最上位の馬を軸1頭目に選ぶ（100倍超の大穴が軸1頭目になるのを防止）。
    """
    for cap in (max_odds, 50.0):
        sub = pool_df[pool_df["win_odds"] <= cap]
        if not sub.empty:
            return int(sub.iloc[0]["horse_num"])
    return int(pool_df.iloc[0]["horse_num"])


def build_budget_mode_tickets(
    horses_df: pd.DataFrame,
    pairs_df: pd.DataFrame,
    exacta_df: pd.DataFrame,
    trio_df: pd.DataFrame,
    exclude_fav1: bool = False,
    style_mode: str = "balanced",
) -> dict:
    """
    300円 / 500円 / 2000円の各予算モード買い目を構築する。
    ・超大穴（単勝30倍超）を軸1頭目にしない安全装置を搭載
    ・軸2頭・相手5頭・BOX候補の馬番リストはすべて馬番昇順で返す
    """
    h_df = horses_df.copy()
    h_df["popularity"] = h_df["win_odds"].rank(method="min", ascending=True).astype(int)
    h_df["win_ev"] = (h_df["pred_win_pct"] / 100.0) * h_df["win_odds"]
    h_df = h_df.sort_values("pred_win_pct", ascending=False).reset_index(drop=True)

    fav1_nums = set(h_df.loc[h_df["popularity"] == 1, "horse_num"].astype(int).tolist()) if exclude_fav1 else set()
    pool_df = h_df[~h_df["horse_num"].astype(int).isin(fav1_nums)].reset_index(drop=True)
    if len(pool_df) < 3:
        pool_df = h_df.copy()

    # 1. 軸2頭（axis）と相手5頭（followers）の選定
    axis1_odds_cap = 20.0 if style_mode == "solid" else (45.0 if style_mode == "upset" else 30.0)
    axis1 = _pick_safe_axis1(pool_df, max_odds=axis1_odds_cap)

    rem_after_a1 = pool_df[pool_df["horse_num"].astype(int) != axis1].copy()
    if style_mode == "solid":
        cand_a2 = rem_after_a1[rem_after_a1["win_odds"] <= 25.0]
        if cand_a2.empty:
            cand_a2 = rem_after_a1
        axis2 = int(cand_a2.iloc[0]["horse_num"])
    elif style_mode == "upset":
        cand_a2 = rem_after_a1.head(7).copy()
        cand_a2["_a2_sc"] = _score_tickets(cand_a2["pred_place_pct"], cand_a2["win_ev"], "upset")
        axis2 = int(cand_a2.sort_values("_a2_sc", ascending=False).iloc[0]["horse_num"])
    else:
        cand_a2 = rem_after_a1[rem_after_a1["win_odds"] <= 40.0].head(6).copy()
        if cand_a2.empty:
            cand_a2 = rem_after_a1.head(6).copy()
        cand_a2["_a2_sc"] = _score_tickets(cand_a2["pred_place_pct"], cand_a2["win_ev"], "balanced")
        axis2 = int(cand_a2.sort_values("_a2_sc", ascending=False).iloc[0]["horse_num"])

    # 軸2頭（本命側）も馬番昇順で確定
    axis_pair = sorted([axis1, axis2])
    axis_set = set(axis_pair)

    if not trio_df.empty:
        t_with_ax = trio_df[
            trio_df.apply(
                lambda r: axis_set.issubset({int(r["horse_num_1"]), int(r["horse_num_2"]), int(r["horse_num_3"])}),
                axis=1,
            )
        ].copy()
        if exclude_fav1 and fav1_nums:
            t_filtered = t_with_ax[
                ~t_with_ax.apply(
                    lambda r: bool(fav1_nums & ({int(r["horse_num_1"]), int(r["horse_num_2"]), int(r["horse_num_3"])} - axis_set)),
                    axis=1,
                )
            ]
            if len(t_filtered) >= 5:
                t_with_ax = t_filtered

        t_with_ax["_sc"] = _score_tickets(t_with_ax["三連複的中率(%)"], t_with_ax["三連複期待値(EV)"], style_mode)
        t_picked = t_with_ax.sort_values("_sc", ascending=False).head(5).copy()

        foll_nums = []
        for _, r in t_picked.iterrows():
            third = ({int(r["horse_num_1"]), int(r["horse_num_2"]), int(r["horse_num_3"])} - axis_set)
            if third:
                foll_nums.append(int(next(iter(third))))
        followers = sorted(foll_nums)

        t_picked["_sort_third"] = t_picked.apply(
            lambda r: next(iter({int(r["horse_num_1"]), int(r["horse_num_2"]), int(r["horse_num_3"])} - axis_set)),
            axis=1,
        )
        t_picked = t_picked.sort_values("_sort_third", ascending=True).drop(columns=["_sc", "_sort_third"]).reset_index(drop=True)
        t_picked["券種"] = "三連複"
        t_picked["購入額(円)"] = 100
        t_picked["想定払戻(円)"] = (t_picked["三連複オッズ"] * 100).round().astype(int)
    else:
        followers = sorted(pool_df[~pool_df["horse_num"].astype(int).isin(axis_set)]["horse_num"].astype(int).head(5).tolist())
        t_picked = pd.DataFrame(columns=["券種", "組み合わせ", "馬名トリオ", "三連複オッズ", "三連複的中率(%)", "三連複期待値(EV)", "購入額(円)", "想定払戻(円)"])

    mode_500 = {
        "axis": axis_pair,
        "followers": followers,
        "tickets_df": t_picked,
        "total_cost": int(len(t_picked) * 100),
    }

    # 2. 300円モード（全券種から現実的かつ妙味のある厳選3点）
    cand_rows = []
    win_pool = pool_df[pool_df["win_odds"] <= (25.0 if style_mode == "solid" else 50.0)].head(6)
    for _, r in win_pool.iterrows():
        cand_rows.append({
            "券種": "単勝",
            "組み合わせ": f"{int(r['horse_num']):02d}",
            "対象馬名": str(r["horse_name"]),
            "オッズ": round(float(r["win_odds"]), 1),
            "的中率(%)": round(float(r["pred_win_pct"]), 2),
            "期待値(EV)": round(float(r["win_ev"]), 2),
        })

    top_set = set(pool_df["horse_num"].astype(int).head(7).tolist()) | axis_set

    if not pairs_df.empty:
        p_sub = pairs_df[
            pairs_df["horse_num_1"].astype(int).isin(top_set) & pairs_df["horse_num_2"].astype(int).isin(top_set)
        ].copy()
        for _, r in p_sub.iterrows():
            if float(r["馬連的中率(%)"]) >= 1.5 and float(r["馬連オッズ"]) <= 120.0:
                cand_rows.append({
                    "券種": "馬連",
                    "組み合わせ": str(r["組み合わせ"]),
                    "対象馬名": str(r["馬名ペア"]),
                    "オッズ": round(float(r["馬連オッズ"]), 1),
                    "的中率(%)": round(float(r["馬連的中率(%)"]), 2),
                    "期待値(EV)": round(float(r["馬連期待値(EV)"]), 2),
                })
            if float(r["ワイド的中率(%)"]) >= 5.0 and float(r["ワイドオッズ"]) <= 60.0:
                cand_rows.append({
                    "券種": "ワイド",
                    "組み合わせ": str(r["組み合わせ"]),
                    "対象馬名": str(r["馬名ペア"]),
                    "オッズ": round(float(r["ワイドオッズ"]), 1),
                    "的中率(%)": round(float(r["ワイド的中率(%)"]), 2),
                    "期待値(EV)": round(float(r["ワイド期待値(EV)"]), 2),
                })

    if not t_picked.empty:
        for _, r in t_picked.head(3).iterrows():
            if float(r["三連複的中率(%)"]) >= 0.8:
                cand_rows.append({
                    "券種": "三連複",
                    "組み合わせ": str(r["組み合わせ"]),
                    "対象馬名": str(r["馬名トリオ"]),
                    "オッズ": round(float(r["三連複オッズ"]), 1),
                    "的中率(%)": round(float(r["三連複的中率(%)"]), 2),
                    "期待値(EV)": round(float(r["三連複期待値(EV)"]), 2),
                })

    if cand_rows:
        df_cands = pd.DataFrame(cand_rows)
        df_cands["_sc"] = _score_tickets(df_cands["的中率(%)"], df_cands["期待値(EV)"], style_mode)
        df_cands = df_cands.sort_values("_sc", ascending=False).reset_index(drop=True)

        picked_300 = []
        type_cnt: dict[str, int] = {}
        used_combo = set()
        for _, r in df_cands.iterrows():
            tp = str(r["券種"])
            cb = str(r["組み合わせ"])
            if type_cnt.get(tp, 0) >= 2 or (tp, cb) in used_combo:
                continue
            picked_300.append(r)
            type_cnt[tp] = type_cnt.get(tp, 0) + 1
            used_combo.add((tp, cb))
            if len(picked_300) >= 3:
                break
        df_300 = pd.DataFrame(picked_300).drop(columns=["_sc"], errors="ignore").reset_index(drop=True)
    else:
        df_300 = pd.DataFrame(columns=["券種", "組み合わせ", "対象馬名", "オッズ", "的中率(%)", "期待値(EV)"])

    df_300["購入額(円)"] = 100
    df_300["想定払戻(円)"] = (df_300["オッズ"] * 100).round().astype(int) if not df_300.empty else pd.Series(dtype=int)

    mode_300 = {
        "tickets_df": df_300,
        "total_cost": int(len(df_300) * 100),
    }

    # 3. 2000円モード（3連複2頭軸5頭流し 500円 ＋ 馬単4頭BOX 1200円 ＋ ワイド3頭BOX 300円）
    box_pool = pool_df.copy()
    if style_mode == "solid":
        box_pool = box_pool[box_pool["win_odds"] <= 30.0]
        if len(box_pool) < 4:
            box_pool = pool_df.copy()

    box_pool["_bx_sc"] = _score_tickets(box_pool["pred_quinella_pct"], box_pool["win_ev"], style_mode)
    others_for_box = box_pool[~box_pool["horse_num"].astype(int).isin(axis_set)].sort_values("_bx_sc", ascending=False)
    ex_box_raw = list(axis_pair) + others_for_box["horse_num"].astype(int).head(2).tolist()
    exacta_box = sorted(list(dict.fromkeys(ex_box_raw))[:4])

    wide_box_raw = list(axis_pair) + others_for_box["horse_num"].astype(int).head(1).tolist()
    wide_box = sorted(list(dict.fromkeys(wide_box_raw))[:3])

    ex_set = set(exacta_box)
    if not exacta_df.empty and len(exacta_box) >= 2:
        df_ex_2000 = exacta_df[
            exacta_df["horse_num_1"].astype(int).isin(ex_set) & exacta_df["horse_num_2"].astype(int).isin(ex_set)
        ].sort_values(["horse_num_1", "horse_num_2"]).reset_index(drop=True)
        df_ex_2000["券種"] = "馬単"
        df_ex_2000["購入額(円)"] = 100
        df_ex_2000["想定払戻(円)"] = (df_ex_2000["馬単オッズ"] * 100).round().astype(int)
    else:
        df_ex_2000 = pd.DataFrame(columns=["券種", "組み合わせ", "馬名順列", "馬単オッズ", "馬単的中率(%)", "馬単期待値(EV)", "購入額(円)", "想定払戻(円)"])

    wd_set = set(wide_box)
    if not pairs_df.empty and len(wide_box) >= 2:
        df_wd_2000 = pairs_df[
            pairs_df["horse_num_1"].astype(int).isin(wd_set) & pairs_df["horse_num_2"].astype(int).isin(wd_set)
        ].sort_values(["horse_num_1", "horse_num_2"]).reset_index(drop=True)
        df_wd_2000["券種"] = "ワイド"
        df_wd_2000["購入額(円)"] = 100
        df_wd_2000["想定払戻(円)"] = (df_wd_2000["ワイドオッズ"] * 100).round().astype(int)
    else:
        df_wd_2000 = pd.DataFrame(columns=["券種", "組み合わせ", "馬名ペア", "ワイドオッズ", "ワイド的中率(%)", "ワイド期待値(EV)", "購入額(円)", "想定払戻(円)"])

    mode_2000 = {
        "trio_axis": axis_pair,
        "trio_followers": followers,
        "exacta_box": exacta_box,
        "wide_box": wide_box,
        "trio_df": t_picked.copy(),
        "exacta_df": df_ex_2000,
        "wide_df": df_wd_2000,
        "total_cost": int((len(t_picked) + len(df_ex_2000) + len(df_wd_2000)) * 100),
    }

    return {
        "mode_300": mode_300,
        "mode_500": mode_500,
        "mode_2000": mode_2000,
    }


def build_trio_strategies(
    trio_df: pd.DataFrame,
    horses_df: pd.DataFrame,
    ev_threshold: float = 1.15,
    min_prob_pct: float = 0.4,
    max_single_tickets: int = 10,
    max_followers: int = 7,
    exclude_fav1: bool = False,
) -> dict:
    """三連複の自動フォーメーション（1列目・2列目・3列目すべて馬番昇順）と単品買い目を構築する。"""
    h_df = horses_df.copy()
    h_df["popularity"] = h_df["win_odds"].rank(method="min", ascending=True).astype(int)
    h_df = h_df.sort_values("pred_win_pct", ascending=False).reset_index(drop=True)

    fav1_nums = set(h_df.loc[h_df["popularity"] == 1, "horse_num"].astype(int).tolist()) if exclude_fav1 else set()
    pool = h_df[~h_df["horse_num"].astype(int).isin(fav1_nums)].reset_index(drop=True)
    if len(pool) < 4:
        pool = h_df.copy()

    safe_pool = pool[pool["win_odds"] <= 30.0]
    if len(safe_pool) < 2:
        safe_pool = pool
    col1 = sorted(safe_pool["horse_num"].astype(int).head(2).tolist())
    col2 = sorted(pool["horse_num"].astype(int).head(4).tolist())
    col3 = sorted(pool["horse_num"].astype(int).head(max(5, min(max_followers + 1, len(pool)))).tolist())

    valid_keys = set()
    for a in col1:
        for b in col2:
            for c in col3:
                if len({a, b, c}) == 3:
                    valid_keys.add(tuple(sorted([a, b, c])))

    if not trio_df.empty and valid_keys:
        form_df = trio_df[
            trio_df.apply(
                lambda r: (int(r["horse_num_1"]), int(r["horse_num_2"]), int(r["horse_num_3"])) in valid_keys,
                axis=1,
            )
        ].copy()
        form_df = form_df[form_df["三連複的中率(%)"] >= min_prob_pct].sort_values(
            ["horse_num_1", "horse_num_2", "horse_num_3"]
        ).reset_index(drop=True)
    else:
        form_df = pd.DataFrame(columns=["組み合わせ", "馬名トリオ", "三連複オッズ", "三連複的中率(%)", "三連複期待値(EV)"])

    single_df = (
        trio_df[(trio_df["三連複期待値(EV)"] >= ev_threshold) & (trio_df["三連複的中率(%)"] >= min_prob_pct)]
        .sort_values("三連複期待値(EV)", ascending=False)
        .head(max_single_tickets)
        .reset_index(drop=True)
        if not trio_df.empty
        else form_df.copy()
    )

    return {
        "formation": {
            "col1": col1,
            "col2": col2,
            "col3": col3,
            "tickets_df": form_df,
        },
        "single": single_df,
    }
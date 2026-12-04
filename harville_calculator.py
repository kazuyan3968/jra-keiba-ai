from itertools import combinations, permutations
import numpy as np
import pandas as pd


def calculate_horse_place_probs(df: pd.DataFrame, prob_col: str = "win_prob") -> pd.DataFrame:
    """
    ハービル公式を用いて各馬の1着・2着内（連対）・3着内（複勝）確率（%）を算出する。
    """
    res = df.copy().reset_index(drop=True)
    p = np.clip(res[prob_col].to_numpy(dtype=float), 1e-6, 1.0)
    p = p / p.sum()
    n = len(p)

    if n <= 1:
        res["pred_win_pct"] = 100.0
        res["pred_quinella_pct"] = 100.0
        res["pred_place_pct"] = 100.0
        return res

    inv_rem1 = 1.0 / np.maximum(1.0 - p, 1e-9)
    sum_all = float(np.sum(p * inv_rem1))
    p2 = p * (sum_all - p * inv_rem1)

    if n <= 3:
        p3 = np.maximum(0.0, 1.0 - p - p2)
    else:
        p3 = np.zeros(n, dtype=float)
        for j in range(n):
            pj = p[j]
            rem1 = max(1.0 - pj, 1e-9)
            for k in range(n):
                if k == j:
                    continue
                p_jk = pj * (p[k] / rem1)
                rem2 = max(1.0 - pj - p[k], 1e-9)
                scale = p_jk / rem2
                p3 += p * scale
                p3[j] -= p[j] * scale
                p3[k] -= p[k] * scale

    res["pred_win_pct"] = np.clip(p * 100.0, 0.0, 100.0).round(2)
    res["pred_quinella_pct"] = np.clip((p + p2) * 100.0, 0.0, 100.0).round(2)
    res["pred_place_pct"] = np.clip((p + p2 + p3) * 100.0, 0.0, 100.0).round(2)
    return res


def _build_odds_lookup(odds_df: pd.DataFrame | None, key_col: str, val_col: str) -> dict[str, float]:
    if odds_df is None or not isinstance(odds_df, pd.DataFrame) or odds_df.empty:
        return {}
    if key_col not in odds_df.columns or val_col not in odds_df.columns:
        return {}
    out = {}
    for k, v in zip(odds_df[key_col].astype(str), pd.to_numeric(odds_df[val_col], errors="coerce")):
        if pd.notna(v) and float(v) > 1.0:
            out[k.strip()] = float(v)
    return out


def calculate_pair_probabilities(
    df: pd.DataFrame,
    prob_col: str = "win_prob",
    pair_odds_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """馬連・ワイドの全組み合わせ的中率・オッズ・期待値（EV）を算出する。"""
    p = np.clip(df[prob_col].to_numpy(dtype=float), 1e-6, 1.0)
    p = p / p.sum()
    nums = df["horse_num"].astype(int).to_numpy()
    names = df["horse_name"].astype(str).to_numpy()
    odds_arr = np.clip(pd.to_numeric(df["win_odds"], errors="coerce").fillna(25.0).to_numpy(dtype=float), 1.05, 500.0)
    n = len(nums)

    mkt_raw = 0.80 / odds_arr
    mkt_p = mkt_raw / mkt_raw.sum()

    uma_lookup = _build_odds_lookup(pair_odds_df, "combination", "umaren_odds")
    wide_lookup = _build_odds_lookup(pair_odds_df, "combination", "wide_odds")

    rows = []
    for i, j in combinations(range(n), 2):
        h1, h2 = (nums[i], nums[j]) if nums[i] < nums[j] else (nums[j], nums[i])
        n1, n2 = (names[i], names[j]) if nums[i] < nums[j] else (names[j], names[i])
        comb_key = f"{h1:02d}-{h2:02d}"

        pi, pj = p[i], p[j]
        q_uma = pi * (pj / max(1.0 - pi, 1e-9)) + pj * (pi / max(1.0 - pj, 1e-9))

        q_wide = q_uma
        for k in range(n):
            if k == i or k == j:
                continue
            pk = p[k]
            q_wide += (
                pi * (pk / max(1.0 - pi, 1e-9)) * (pj / max(1.0 - pi - pk, 1e-9))
                + pj * (pk / max(1.0 - pj, 1e-9)) * (pi / max(1.0 - pj - pk, 1e-9))
                + pk * (pi / max(1.0 - pk, 1e-9)) * (pj / max(1.0 - pk - pi, 1e-9))
                + pk * (pj / max(1.0 - pk, 1e-9)) * (pi / max(1.0 - pk - pj, 1e-9))
            )
        q_uma = float(np.clip(q_uma, 1e-6, 0.98))
        q_wide = float(np.clip(q_wide, q_uma, 0.99))

        mi, mj = mkt_p[i], mkt_p[j]
        m_uma = mi * (mj / max(1.0 - mi, 1e-9)) + mj * (mi / max(1.0 - mj, 1e-9))
        uma_odds = uma_lookup.get(comb_key, float(np.clip(0.775 / max(m_uma, 1e-5), 1.3, 999.0)))
        wide_odds = wide_lookup.get(comb_key, float(np.clip(0.775 / max(min(0.85, m_uma * 3.1), 1e-5), 1.1, 250.0)))

        rows.append({
            "h1": int(h1),
            "h2": int(h2),
            "組み合わせ": comb_key,
            "馬名ペア": f"{n1} - {n2}",
            "馬連オッズ": round(uma_odds, 1),
            "馬連的中率(%)": round(q_uma * 100.0, 2),
            "馬連期待値(EV)": round(q_uma * uma_odds, 2),
            "ワイドオッズ": round(wide_odds, 1),
            "ワイド的中率(%)": round(q_wide * 100.0, 2),
            "ワイド期待値(EV)": round(q_wide * wide_odds, 2),
        })

    return pd.DataFrame(rows)


def calculate_exacta_probabilities(
    df: pd.DataFrame,
    prob_col: str = "win_prob",
    exacta_odds_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """馬単の全順列的中率・オッズ・期待値（EV）を算出する。"""
    p = np.clip(df[prob_col].to_numpy(dtype=float), 1e-6, 1.0)
    p = p / p.sum()
    nums = df["horse_num"].astype(int).to_numpy()
    names = df["horse_name"].astype(str).to_numpy()
    odds_arr = np.clip(pd.to_numeric(df["win_odds"], errors="coerce").fillna(25.0).to_numpy(dtype=float), 1.05, 500.0)
    n = len(nums)

    mkt_raw = 0.80 / odds_arr
    mkt_p = mkt_raw / mkt_raw.sum()
    ex_lookup = _build_odds_lookup(exacta_odds_df, "combination", "exacta_odds")

    rows = []
    for i, j in permutations(range(n), 2):
        h1, h2 = int(nums[i]), int(nums[j])
        comb_key = f"{h1:02d}→{h2:02d}"
        alt_key = f"{h1:02d}>{h2:02d}"

        q_ex = float(np.clip(p[i] * (p[j] / max(1.0 - p[i], 1e-9)), 1e-6, 0.98))
        m_ex = mkt_p[i] * (mkt_p[j] / max(1.0 - mkt_p[i], 1e-9))
        ex_odds = ex_lookup.get(
            comb_key,
            ex_lookup.get(alt_key, float(np.clip(0.75 / max(m_ex, 1e-5), 1.5, 1999.0))),
        )

        rows.append({
            "h1": h1,
            "h2": h2,
            "組み合わせ": comb_key,
            "馬名順列": f"{names[i]} → {names[j]}",
            "馬単オッズ": round(ex_odds, 1),
            "馬単的中率(%)": round(q_ex * 100.0, 2),
            "馬単期待値(EV)": round(q_ex * ex_odds, 2),
        })

    return pd.DataFrame(rows)


def calculate_trio_probabilities(
    df: pd.DataFrame,
    prob_col: str = "win_prob",
    trio_odds_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """三連複の全組み合わせ的中率・オッズ・期待値（EV）を算出する。"""
    p = np.clip(df[prob_col].to_numpy(dtype=float), 1e-6, 1.0)
    p = p / p.sum()
    nums = df["horse_num"].astype(int).to_numpy()
    names = df["horse_name"].astype(str).to_numpy()
    odds_arr = np.clip(pd.to_numeric(df["win_odds"], errors="coerce").fillna(25.0).to_numpy(dtype=float), 1.05, 500.0)
    n = len(nums)

    mkt_raw = 0.80 / odds_arr
    mkt_p = mkt_raw / mkt_raw.sum()
    trio_lookup = _build_odds_lookup(trio_odds_df, "combination", "trio_odds")

    rows = []
    for i, j, k in combinations(range(n), 3):
        tri = sorted(
            [
                (int(nums[i]), names[i], p[i], mkt_p[i]),
                (int(nums[j]), names[j], p[j], mkt_p[j]),
                (int(nums[k]), names[k], p[k], mkt_p[k]),
            ],
            key=lambda x: x[0],
        )
        h1, h2, h3 = tri[0][0], tri[1][0], tri[2][0]
        comb_key = f"{h1:02d}-{h2:02d}-{h3:02d}"

        ps = (tri[0][2], tri[1][2], tri[2][2])
        q_trio = 0.0
        for a, b, c in permutations(ps, 3):
            q_trio += a * (b / max(1.0 - a, 1e-9)) * (c / max(1.0 - a - b, 1e-9))
        q_trio = float(np.clip(q_trio, 1e-6, 0.98))

        ms = (tri[0][3], tri[1][3], tri[2][3])
        m_trio = 0.0
        for a, b, c in permutations(ms, 3):
            m_trio += a * (b / max(1.0 - a, 1e-9)) * (c / max(1.0 - a - b, 1e-9))

        trio_odds = trio_lookup.get(comb_key, float(np.clip(0.75 / max(m_trio, 1e-6), 2.0, 5000.0)))

        rows.append({
            "h1": h1,
            "h2": h2,
            "h3": h3,
            "組み合わせ": comb_key,
            "馬名トリオ": f"{tri[0][1]} - {tri[1][1]} - {tri[2][1]}",
            "三連複オッズ": round(trio_odds, 1),
            "三連複的中率(%)": round(q_trio * 100.0, 2),
            "三連複期待値(EV)": round(q_trio * trio_odds, 2),
        })

    return pd.DataFrame(rows)


def _select_trio_axis_and_followers(
    horses_df: pd.DataFrame,
    exclude_fav1: bool = False,
    style_mode: str = "balanced",
    max_axis_odds: float = 20.0,
) -> tuple[list[int], list[int]]:
    """
    3連複の軸2頭・相手5頭を選定する。
    ・軸2頭は的中率を最優先し、純粋に「3着内率（pred_place_pct）」の上位2頭（安全オッズ上限内）に固定。
    ・期待値（EV）による妙味狙いは相手5頭（ヒモ）側で調整する。
    """
    df = horses_df.copy()
    df["horse_num"] = df["horse_num"].astype(int)
    df["win_odds"] = pd.to_numeric(df["win_odds"], errors="coerce").fillna(25.0)
    df["popularity"] = df["win_odds"].rank(method="min", ascending=True).astype(int)
    df["win_ev"] = (df["pred_win_pct"] / 100.0) * df["win_odds"]

    pool = df.copy()
    if exclude_fav1:
        no_fav1 = pool[pool["popularity"] != 1]
        if len(no_fav1) >= 2:
            pool = no_fav1

    axis_cap = 15.0 if style_mode == "solid" else (30.0 if style_mode == "upset" else float(max_axis_odds))
    safe_pool = pool[pool["win_odds"] <= axis_cap].sort_values(
        ["pred_place_pct", "pred_win_pct"], ascending=[False, False]
    )
    if len(safe_pool) < 2:
        safe_pool = pool[pool["win_odds"] <= 50.0].sort_values(
            ["pred_place_pct", "pred_win_pct"], ascending=[False, False]
        )
    if len(safe_pool) < 2:
        safe_pool = pool.sort_values(["pred_place_pct", "pred_win_pct"], ascending=[False, False])

    axis_nums = safe_pool["horse_num"].head(2).astype(int).tolist()

    rem = df[~df["horse_num"].isin(axis_nums)].copy()
    if style_mode == "solid":
        rem = rem.sort_values(["pred_place_pct", "pred_win_pct"], ascending=[False, False])
    elif style_mode == "upset":
        ev_c = np.clip(rem["win_ev"].to_numpy(dtype=float), 0.3, 3.0)
        pl_c = np.clip(rem["pred_place_pct"].to_numpy(dtype=float), 1.0, 95.0)
        rem["_f_sc"] = (pl_c ** 0.65) * (ev_c ** 0.85)
        rem = rem.sort_values("_f_sc", ascending=False)
    else:
        ev_c = np.clip(rem["win_ev"].to_numpy(dtype=float), 0.4, 2.5)
        pl_c = np.clip(rem["pred_place_pct"].to_numpy(dtype=float), 1.0, 95.0)
        rem["_f_sc"] = (pl_c ** 0.90) * (ev_c ** 0.35)
        rem = rem.sort_values("_f_sc", ascending=False)

    follower_nums = rem["horse_num"].head(5).astype(int).tolist()
    return sorted(axis_nums), sorted(follower_nums)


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
    300円 / 500円 / 2000円モードの推奨買い目を一括構築する。
    """
    df_h = horses_df.copy()
    df_h["horse_num"] = df_h["horse_num"].astype(int)
    df_h["win_odds"] = pd.to_numeric(df_h["win_odds"], errors="coerce").fillna(25.0)
    df_h["popularity"] = df_h["win_odds"].rank(method="min", ascending=True).astype(int)
    df_h["win_ev"] = (df_h["pred_win_pct"] / 100.0) * df_h["win_odds"]

    # --- 1. 500円モード：3連複 2頭軸5頭流し（5点） ---
    axis2, foll5 = _select_trio_axis_and_followers(
        df_h, exclude_fav1=exclude_fav1, style_mode=style_mode, max_axis_odds=max_axis_odds
    )
    ax_set = set(axis2)
    fl_set = set(foll5)

    trio_rows = []
    if not trio_df.empty and len(axis2) == 2:
        for _, tr in trio_df.iterrows():
            s = {int(tr["h1"]), int(tr["h2"]), int(tr["h3"])}
            if ax_set.issubset(s):
                third = next(iter(s - ax_set))
                if third in fl_set:
                    r_d = tr.to_dict()
                    r_d["券種"] = "三連複"
                    r_d["購入額(円)"] = 100
                    r_d["想定払戻(円)"] = int(round(float(tr["三連複オッズ"]) * 100))
                    trio_rows.append(r_d)
    df_500 = pd.DataFrame(trio_rows)
    if not df_500.empty:
        df_500 = df_500.sort_values("組み合わせ").reset_index(drop=True)
    cost_500 = int(df_500["購入額(円)"].sum()) if not df_500.empty else 0

    # --- 2. 300円モード：全券種から現実的＆妙味のある厳選3点 ---
    cands = []
    for _, r in df_h.iterrows():
        if exclude_fav1 and int(r["popularity"]) == 1:
            continue
        prob = float(r["pred_win_pct"])
        ev = float(r["win_ev"])
        odds = float(r["win_odds"])
        if prob >= 5.0 and odds <= 40.0:
            cands.append({
                "券種": "単勝",
                "組み合わせ": f"{int(r['horse_num']):02d}",
                "対象馬名": str(r["horse_name"]),
                "オッズ": round(odds, 1),
                "的中率(%)": round(prob, 2),
                "期待値(EV)": round(ev, 2),
                "購入額(円)": 100,
                "想定払戻(円)": int(round(odds * 100)),
            })

    if not pairs_df.empty:
        for _, r in pairs_df.iterrows():
            if float(r["馬連的中率(%)"]) >= 3.0 and float(r["馬連オッズ"]) <= 60.0:
                cands.append({
                    "券種": "馬連",
                    "組み合わせ": str(r["組み合わせ"]),
                    "対象馬名": str(r["馬名ペア"]),
                    "オッズ": float(r["馬連オッズ"]),
                    "的中率(%)": float(r["馬連的中率(%)"]),
                    "期待値(EV)": float(r["馬連期待値(EV)"]),
                    "購入額(円)": 100,
                    "想定払戻(円)": int(round(float(r["馬連オッズ"]) * 100)),
                })
            if float(r["ワイド的中率(%)"]) >= 12.0 and float(r["ワイドオッズ"]) <= 30.0:
                cands.append({
                    "券種": "ワイド",
                    "組み合わせ": str(r["組み合わせ"]),
                    "対象馬名": str(r["馬名ペア"]),
                    "オッズ": float(r["ワイドオッズ"]),
                    "的中率(%)": float(r["ワイド的中率(%)"]),
                    "期待値(EV)": float(r["ワイド期待値(EV)"]),
                    "購入額(円)": 100,
                    "想定払戻(円)": int(round(float(r["ワイドオッズ"]) * 100)),
                })

    df_cands = pd.DataFrame(cands)
    if not df_cands.empty:
        ev_c = np.clip(df_cands["期待値(EV)"].to_numpy(dtype=float), 0.3, 3.0)
        pr_c = np.clip(df_cands["的中率(%)"].to_numpy(dtype=float), 1.0, 90.0)
        if style_mode == "solid":
            df_cands["_sc"] = (pr_c ** 1.0) * (ev_c ** 0.35)
        elif style_mode == "upset":
            df_cands["_sc"] = (pr_c ** 0.45) * (ev_c ** 1.1)
        else:
            df_cands["_sc"] = (pr_c ** 0.75) * (ev_c ** 0.65)
        df_300 = df_cands.sort_values("_sc", ascending=False).head(3).drop(columns=["_sc"]).reset_index(drop=True)
    else:
        df_300 = pd.DataFrame(columns=["券種", "組み合わせ", "対象馬名", "オッズ", "的中率(%)", "期待値(EV)", "購入額(円)", "想定払戻(円)"])
    cost_300 = int(df_300["購入額(円)"].sum()) if not df_300.empty else 0

    # --- 3. 2000円モード：3連複5点(500円) + 馬単4頭BOX(1200円) + ワイド3頭BOX(300円) ---
    box_pool = df_h.copy()
    if exclude_fav1:
        nf = box_pool[box_pool["popularity"] != 1]
        if len(nf) >= 4:
            box_pool = nf
    box_sorted = box_pool.sort_values(["pred_place_pct", "pred_win_pct"], ascending=[False, False])
    exacta_box = sorted(box_sorted["horse_num"].head(4).astype(int).tolist())
    wide_box = sorted(box_sorted["horse_num"].head(3).astype(int).tolist())

    ex_set = set(exacta_box)
    df_ex_2000 = exacta_df[exacta_df["h1"].isin(ex_set) & exacta_df["h2"].isin(ex_set)].copy() if not exacta_df.empty else pd.DataFrame()
    if not df_ex_2000.empty:
        df_ex_2000["購入額(円)"] = 100
        df_ex_2000["想定払戻(円)"] = (df_ex_2000["馬単オッズ"] * 100).round().astype(int)
        df_ex_2000 = df_ex_2000.sort_values("組み合わせ").reset_index(drop=True)

    wd_set = set(wide_box)
    df_wd_2000 = pairs_df[pairs_df["h1"].isin(wd_set) & pairs_df["h2"].isin(wd_set)].copy() if not pairs_df.empty else pd.DataFrame()
    if not df_wd_2000.empty:
        df_wd_2000["購入額(円)"] = 100
        df_wd_2000["想定払戻(円)"] = (df_wd_2000["ワイドオッズ"] * 100).round().astype(int)
        df_wd_2000 = df_wd_2000.sort_values("組み合わせ").reset_index(drop=True)

    cost_2000 = cost_500 + (len(df_ex_2000) * 100) + (len(df_wd_2000) * 100)

    return {
        "mode_300": {
            "tickets_df": df_300,
            "total_cost": cost_300,
        },
        "mode_500": {
            "axis": axis2,
            "followers": foll5,
            "tickets_df": df_500,
            "total_cost": cost_500,
        },
        "mode_2000": {
            "trio_axis": axis2,
            "trio_followers": foll5,
            "exacta_box": exacta_box,
            "wide_box": wide_box,
            "trio_df": df_500,
            "exacta_df": df_ex_2000,
            "wide_df": df_wd_2000,
            "total_cost": cost_2000,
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
    """詳細タブ用の三連複自動フォーメーションを構築する。"""
    df_h = horses_df.copy()
    df_h["horse_num"] = df_h["horse_num"].astype(int)
    df_h["win_odds"] = pd.to_numeric(df_h["win_odds"], errors="coerce").fillna(25.0)
    df_h["popularity"] = df_h["win_odds"].rank(method="min", ascending=True).astype(int)

    pool = df_h.copy()
    if exclude_fav1:
        nf = pool[pool["popularity"] != 1]
        if len(nf) >= 3:
            pool = nf

    ordered = pool.sort_values(["pred_place_pct", "pred_win_pct"], ascending=[False, False])["horse_num"].astype(int).tolist()
    col1 = sorted(ordered[:1])
    col2 = sorted(ordered[1:4])
    col3 = sorted(ordered[1 : min(len(ordered), 1 + max_followers)])

    s1, s2, s3 = set(col1), set(col2), set(col3)
    form_rows = []
    if not trio_df.empty and s1 and s2 and s3:
        for _, r in trio_df.iterrows():
            hs = {int(r["h1"]), int(r["h2"]), int(r["h3"])}
            if not (hs & s1):
                continue
            rem2 = hs - s1
            if any((a in s2 and b in s3) or (b in s2 and a in s3) for a, b in [tuple(rem2)]) if len(rem2) == 2 else False:
                if float(r["三連複的中率(%)"]) >= min_prob_pct:
                    form_rows.append(r.to_dict())

    form_df = pd.DataFrame(form_rows)
    if not form_df.empty:
        form_df = form_df.sort_values("三連複期待値(EV)", ascending=False).head(max_single_tickets).reset_index(drop=True)

    return {
        "formation": {
            "col1": col1,
            "col2": col2,
            "col3": col3,
            "tickets_df": form_df,
        }
    }
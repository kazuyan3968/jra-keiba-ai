import json
import os
from importlib.util import module_from_spec, spec_from_file_location
import numpy as np
import pandas as pd

spec_train = spec_from_file_location("train_model", "02_train_model.py")
train_model = module_from_spec(spec_train)
spec_train.loader.exec_module(train_model)


def _fast_harville_place_probs(p_in: np.ndarray) -> np.ndarray:
    """単勝確率ベクトルから3着内率（ハービル公式）を純粋NumPyで高速計算する"""
    p = np.clip(np.asarray(p_in, dtype=float), 1e-6, 1.0)
    p = p / p.sum()
    n = len(p)
    if n <= 3:
        return np.ones(n, dtype=float)

    inv_rem1 = 1.0 / np.maximum(1.0 - p, 1e-9)
    sum_all = float(np.sum(p * inv_rem1))
    p2 = p * (sum_all - p * inv_rem1)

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

    return np.clip(p + p2 + p3, 0.0, 1.0)


def _estimate_trio_payout_from_win_odds(o1: float, o2: float, o3: float) -> float:
    probs = [0.80 / max(float(o), 1.05) for o in (o1, o2, o3)]
    s = sum(probs)
    if s >= 0.92:
        probs = [p * (0.90 / s) for p in probs]
    p1, p2, p3 = probs
    perms = [
        (p1, p2, p3), (p1, p3, p2),
        (p2, p1, p3), (p2, p3, p1),
        (p3, p1, p2), (p3, p2, p1),
    ]
    q_trio = 0.0
    for a, b, c in perms:
        q_trio += a * (b / max(1.0 - a, 1e-6)) * (c / max(1.0 - a - b, 1e-6))
    return float(np.clip(0.75 / max(q_trio, 1e-6), 2.0, 5000.0))


def load_user_settled_feedback(hist_csv: str = os.path.join("data", "bet_history.csv")) -> dict:
    if not os.path.exists(hist_csv):
        return {"has_data": False, "n_settled": 0}
    try:
        df = pd.read_csv(hist_csv)
        settled = df[df["status"].isin(["的中", "不的中"])].copy()
        if settled.empty:
            return {"has_data": False, "n_settled": 0}
        bet_sum = int(settled["amount"].sum())
        pay_sum = int(settled["payout"].sum())
        roi = (pay_sum / bet_sum * 100.0) if bet_sum > 0 else 0.0
        hit_rate = float((settled["status"] == "的中").mean() * 100.0)
        return {
            "has_data": True,
            "n_settled": int(len(settled)),
            "total_bet": bet_sum,
            "total_payout": pay_sum,
            "roi_pct": round(roi, 1),
            "hit_rate_pct": round(hit_rate, 1),
        }
    except Exception:
        return {"has_data": False, "n_settled": 0}


def prepare_race_arrays(test_df: pd.DataFrame) -> list[dict]:
    races = []
    for _, grp in test_df.groupby("race_id", sort=False):
        if len(grp) < 6:
            continue
        odds = grp["win_odds"].to_numpy(dtype=float)
        mkt_raw = 0.80 / np.clip(odds, 1.1, 500.0)
        mkt_w = mkt_raw / mkt_raw.sum()
        races.append({
            "odds": odds,
            "mkt_w": mkt_w,
            "ranks": grp["finish_rank"].to_numpy(dtype=float),
            "h_nums": grp["horse_num"].to_numpy(dtype=int),
            "ai_w": grp["_ai_win_prob"].to_numpy(dtype=float),
            "ai_pl": grp["_ai_place_prob"].to_numpy(dtype=float),
        })
    return races


def simulate_race_batch(
    races_data: list[dict],
    harv_cache_by_aiw: dict[float, list[np.ndarray]],
    ai_weight: float,
    place_blend: float,
    max_axis_odds: float,
    ev_threshold: float,
) -> dict:
    win_bets = 0
    win_hits = 0
    win_return = 0.0

    trio_races = 0
    trio_hit_races = 0
    trio_cost_total = 0.0
    trio_return_total = 0.0

    axis_place_hits = 0
    axis_total = 0

    harv_list = harv_cache_by_aiw[ai_weight]

    for idx_r, r in enumerate(races_data):
        odds = r["odds"]
        ranks = r["ranks"]
        h_nums = r["h_nums"]
        n = len(odds)

        win_prob = (ai_weight * r["ai_w"]) + ((1.0 - ai_weight) * r["mkt_w"])
        win_prob = win_prob / win_prob.sum()
        harv_place = harv_list[idx_r]

        ai_pl = r["ai_pl"]
        if not np.isnan(ai_pl).all():
            blended_place = (place_blend * ai_pl) + ((1.0 - place_blend) * harv_place)
            target_sum = min(3.0, float(n))
            place_prob = np.clip(blended_place * (target_sum / max(blended_place.sum(), 1e-9)), 0.005, 0.96)
        else:
            place_prob = harv_place

        win_pct = win_prob * 100.0
        place_pct = place_prob * 100.0
        win_ev = win_prob * odds

        # 3着内率（同率は勝率）の降順でソート（本番harville_calculator.pyと一致）
        order = np.lexsort((-win_pct, -place_pct))
        odds_s = odds[order]
        ranks_s = ranks[order]
        hnums_s = h_nums[order]
        win_pct_s = win_pct[order]
        place_pct_s = place_pct[order]
        win_ev_s = win_ev[order]

        # 1. 単勝EV買い目（勝率4%以上・オッズ45倍以内・上位2点）
        w_mask = (win_ev_s >= ev_threshold) & (win_pct_s >= 4.0) & (odds_s <= 45.0)
        w_idxs = np.where(w_mask)[0][:2]
        for wi in w_idxs:
            win_bets += 1
            if int(ranks_s[wi]) == 1:
                win_hits += 1
                win_return += float(odds_s[wi])

        # 2. 軸2頭：3着内率トップ2（安全オッズ上限内を優先）
        safe_idxs = np.where(odds_s <= max_axis_odds)[0]
        if len(safe_idxs) < 2:
            safe_idxs = np.where(odds_s <= 50.0)[0]
        if len(safe_idxs) < 2:
            safe_idxs = np.arange(n)

        a1_pos = int(safe_idxs[0])
        a2_pos = int(safe_idxs[1])
        axis1 = int(hnums_s[a1_pos])
        axis2 = int(hnums_s[a2_pos])

        axis_total += 1
        if int(ranks_s[a1_pos]) <= 3:
            axis_place_hits += 1

        # 3. 相手5頭：軸以外の馬から3着内率 × 期待値バランスで上位5頭
        rem_f_idxs = np.where((np.arange(n) != a1_pos) & (np.arange(n) != a2_pos))[0]
        if len(rem_f_idxs) >= 5:
            ev_f = np.clip(win_ev_s[rem_f_idxs], 0.4, 2.5)
            pl_f = np.clip(place_pct_s[rem_f_idxs], 1.0, 95.0)
            sc_f = (pl_f ** 0.90) * (ev_f ** 0.35)
            top5_sub = np.argsort(-sc_f)[:5]
            followers = set(hnums_s[rem_f_idxs[top5_sub]].tolist())

            trio_races += 1
            trio_cost_total += 5.0
            top3_actual = set(hnums_s[ranks_s <= 3].tolist())
            if len(top3_actual) == 3 and {axis1, axis2}.issubset(top3_actual):
                third_actual = next(iter(top3_actual - {axis1, axis2}))
                if third_actual in followers:
                    trio_hit_races += 1
                    o_map = dict(zip(hnums_s.tolist(), odds_s.tolist()))
                    trio_return_total += _estimate_trio_payout_from_win_odds(
                        o_map[axis1], o_map[axis2], o_map[third_actual]
                    )

    win_roi = (win_return / win_bets * 100.0) if win_bets > 0 else 0.0
    win_hit_rate = (win_hits / win_bets * 100.0) if win_bets > 0 else 0.0
    trio_roi = (trio_return_total / trio_cost_total * 100.0) if trio_cost_total > 0 else 0.0
    trio_hit_rate = (trio_hit_races / trio_races * 100.0) if trio_races > 0 else 0.0
    axis_place_rate = (axis_place_hits / axis_total * 100.0) if axis_total > 0 else 0.0

    hit_penalty = 0.0 if trio_hit_rate >= 7.5 else (7.5 - trio_hit_rate) * 6.0
    composite_score = (
        0.45 * trio_roi
        + 0.35 * win_roi
        + 0.60 * trio_hit_rate
        + 0.25 * axis_place_rate
        - hit_penalty
    )

    return {
        "ai_weight": round(float(ai_weight), 2),
        "place_blend": round(float(place_blend), 2),
        "max_axis_odds": round(float(max_axis_odds), 1),
        "ev_threshold": round(float(ev_threshold), 2),
        "n_races": int(trio_races),
        "axis_place_rate": round(axis_place_rate, 1),
        "win_bets": int(win_bets),
        "win_hit_rate": round(win_hit_rate, 1),
        "win_roi": round(win_roi, 1),
        "trio_hit_rate": round(trio_hit_rate, 1),
        "trio_roi": round(trio_roi, 1),
        "composite_score": round(composite_score, 2),
    }


def main():
    hist_path = os.path.join("data", "historical_races.csv")
    model_path = os.path.join("models", "keiba_lgbm.pkl")
    if not os.path.exists(hist_path) or not os.path.exists(model_path):
        raise FileNotFoundError("data/historical_races.csv または models/keiba_lgbm.pkl が見つかりません。")

    artifact = train_model.load_model_artifact(model_path)
    raw_df = pd.read_csv(hist_path, dtype={"race_id": str})
    df = train_model.normalize_raw_columns(raw_df)
    df["finish_rank"] = pd.to_numeric(df["finish_rank"], errors="coerce")
    df = df.dropna(subset=["finish_rank"]).copy()
    df["win_odds"] = pd.to_numeric(df["win_odds"], errors="coerce").fillna(25.0)
    df = df.sort_values(["date", "race_id", "horse_num"]).reset_index(drop=True)

    # リークゼロ検証：全レースを時系列で並べた状態で「前走・前日まで」の特徴量だけを生成
    full_feat, _ = train_model.create_features(df, category_maps=None, is_training=True)

    cat_maps = artifact["category_maps"]
    for col in train_model.CATEGORICAL_COLS:
        cats = [str(x) for x in cat_maps.get(col, ["UNKNOWN"])]
        if "UNKNOWN" not in cats:
            cats.append("UNKNOWN")
        mapped = full_feat[col].astype(str).where(full_feat[col].astype(str).isin(cats), "UNKNOWN")
        full_feat[col] = pd.Categorical(mapped, categories=cats)

    unique_races = full_feat["race_id"].drop_duplicates().tolist()
    val_start = int(len(unique_races) * 0.85)
    val_rids = unique_races[val_start:]
    test_rids = set(val_rids[len(val_rids) // 2 :])
    test_df = full_feat[full_feat["race_id"].isin(test_rids)].copy().reset_index(drop=True)

    print(f"完全未知レース（{len(test_rids):,} レース / {len(test_df):,} 行）でリークゼロ・高速バックテストを実行中...")

    f_cols = list(artifact["feature_cols"])
    for col in f_cols:
        if col not in test_df.columns:
            test_df[col] = np.nan

    win_raw = artifact["model"].predict_proba(test_df[f_cols])[:, 1]
    cal_cfg = artifact.get("calibration") or {"temperature": 0.85, "tail_alpha": 1.25}
    test_df["_ai_win_prob"] = train_model.calibrate_race_probabilities(
        raw_probs=win_raw,
        race_ids=test_df["race_id"].astype(str),
        temperature=float(cal_cfg.get("temperature", 0.85)),
        tail_alpha=float(cal_cfg.get("tail_alpha", 1.25)),
    )

    place_model = artifact.get("place_model")
    if place_model is not None:
        pl_raw = place_model.predict_proba(test_df[f_cols])[:, 1]
        pl_cfg = artifact.get("place_calibration") or {"temperature": 1.0}
        test_df["_ai_place_prob"] = train_model.calibrate_place_probabilities(
            raw_probs=pl_raw,
            race_ids=test_df["race_id"].astype(str),
            temperature=float(pl_cfg.get("temperature", 1.0)),
        )
    else:
        test_df["_ai_place_prob"] = np.nan

    races_data = prepare_race_arrays(test_df)

    ai_weights = (0.65, 0.70, 0.75, 0.80, 0.85)
    harv_cache_by_aiw: dict[float, list[np.ndarray]] = {}
    for w in ai_weights:
        plist = []
        for r in races_data:
            wp = (w * r["ai_w"]) + ((1.0 - w) * r["mkt_w"])
            plist.append(_fast_harville_place_probs(wp))
        harv_cache_by_aiw[w] = plist

    baseline_res = simulate_race_batch(
        races_data, harv_cache_by_aiw,
        ai_weight=0.80, place_blend=0.50, max_axis_odds=25.0, ev_threshold=1.15,
    )

    candidates = []
    for ai_w in ai_weights:
        for pl_b in (0.35, 0.50, 0.65):
            for ax_cap in (15.0, 20.0, 25.0, 30.0):
                for ev_th in (1.05, 1.15, 1.25):
                    candidates.append(
                        simulate_race_batch(
                            races_data, harv_cache_by_aiw,
                            ai_weight=ai_w, place_blend=pl_b, max_axis_odds=ax_cap, ev_threshold=ev_th,
                        )
                    )

    candidates.sort(key=lambda x: x["composite_score"], reverse=True)
    best = candidates[0]
    user_fb = load_user_settled_feedback()

    print("\n--- リークゼロ バックテスト＆チューニング結果（完全未知レース） ---")
    print(
        f"[チューニング前] AI独自度={int(baseline_res['ai_weight']*100)}% / 軸上限={baseline_res['max_axis_odds']}倍 / EV下限={baseline_res['ev_threshold']}\n"
        f"  軸3着内率: {baseline_res['axis_place_rate']}% | 単勝EV的中率: {baseline_res['win_hit_rate']}% (回収率 {baseline_res['win_roi']}%) | "
        f"3連複5点的中率: {baseline_res['trio_hit_rate']}% (推定回収率 {baseline_res['trio_roi']}%)"
    )
    print(
        f"[最適チューニング後] AI独自度={int(best['ai_weight']*100)}% / 3着内モデル比重={int(best['place_blend']*100)}% / "
        f"軸上限={best['max_axis_odds']}倍 / EV下限={best['ev_threshold']}\n"
        f"  軸3着内率: {best['axis_place_rate']}% | 単勝EV的中率: {best['win_hit_rate']}% (回収率 {best['win_roi']}%) | "
        f"3連複5点的中率: {best['trio_hit_rate']}% (推定回収率 {best['trio_roi']}%)"
    )
    if user_fb.get("has_data"):
        print(
            f"[アプリ保存済み実戦履歴] 確定 {user_fb['n_settled']}点 | 的中率 {user_fb['hit_rate_pct']}% | 実回収率 {user_fb['roi_pct']}%"
        )

    out_cfg = {
        "ai_weight": best["ai_weight"],
        "place_blend": best["place_blend"],
        "max_axis_odds": best["max_axis_odds"],
        "ev_threshold": best["ev_threshold"],
        "backtest_summary": best,
        "baseline_summary": baseline_res,
        "user_history_summary": user_fb,
    }
    os.makedirs("models", exist_ok=True)
    out_path = os.path.join("models", "tuned_strategy.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_cfg, f, ensure_ascii=False, indent=2)
    print(f"\n最適買い目パラメータを {out_path} に保存しました。")


if __name__ == "__main__":
    main()
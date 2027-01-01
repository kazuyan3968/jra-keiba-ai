from datetime import date, datetime, timedelta
from importlib.util import module_from_spec, spec_from_file_location
import html
import json
import os
import re
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import harville_calculator
import win5_engine
import horse_detail_view
import pickup_races_view
import race_list_view
from harville_calculator import (
    build_budget_mode_tickets,
    calculate_exacta_probabilities,
    calculate_horse_place_probs,
    calculate_pair_probabilities,
    calculate_trio_probabilities,
)

st.set_page_config(page_title="ウマゴリズム | 期待値＆買い目シミュレーター", layout="wide")


@st.cache_resource
def _load_numbered_modules():
    """数値プレフィックス付きモジュールをプロセス起動時に1回だけ読み込む（毎回再読込を防止）"""
    def _load_one(mod_name: str, filepath: str):
        spec = spec_from_file_location(mod_name, filepath)
        mod = module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    return (
        _load_one("train_model", "02_train_model.py"),
        _load_one("shutuba_scraper", "06_shutuba_scraper.py"),
        _load_one("bet_tracker", "07_bet_tracker.py"),
    )


train_model, shutuba_scraper, bet_tracker = _load_numbered_modules()

# ==============================================================================
# カスタムCSS
# ==============================================================================
st.markdown(
    """
<style>
.stApp { background-color: #f4f6f9; }
.block-container { padding-top: 3.8rem !important; padding-bottom: 2.5rem; max-width: 1420px; }
div[data-testid="stDeployButton"] { display: none; }

.top-navbar {
    background-color: #16213e; color: #ffffff; padding: 12px 22px; border-radius: 8px;
    display: flex; justify-content: space-between; align-items: center;
    margin-bottom: 12px; box-shadow: 0 2px 6px rgba(0,0,0,0.12); flex-wrap: wrap; gap: 8px;
}
.top-navbar .brand { font-size: 1.25rem; font-weight: 800; letter-spacing: 0.06em; color: #ffffff; }
.top-navbar .nav-badges { display: flex; gap: 8px; align-items: center; font-size: 0.8rem; flex-wrap: wrap; }
.nav-pill { background-color: rgba(255,255,255,0.14); padding: 4px 11px; border-radius: 6px; color: #e2e8f0; font-weight: 600; }
.nav-pill-warn { background-color: #b45309; padding: 4px 11px; border-radius: 6px; color: #ffffff; font-weight: 700; }
.nav-pill-real { background-color: #047857; padding: 4px 11px; border-radius: 6px; color: #ffffff; font-weight: 700; }

.venue-nav-zone + div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] > button,
.race-nav-zone + div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] > button {
    min-height: 40px !important; height: 40px !important; border-radius: 8px !important;
    padding: 4px 10px !important; box-shadow: 0 1px 3px rgba(0,0,0,0.08) !important;
    transition: all 0.12s ease-in-out !important;
}
.venue-nav-zone + div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] > button[kind="secondary"],
.race-nav-zone + div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] > button[kind="secondary"] {
    background-color: #ffffff !important; border: 1.5px solid #cbd5e1 !important; color: #1e293b !important;
}
.venue-nav-zone + div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] > button[kind="secondary"]:hover,
.race-nav-zone + div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] > button[kind="secondary"]:hover {
    border-color: #192442 !important; background-color: #f1f5f9 !important;
}
.venue-nav-zone + div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] > button[kind="primary"],
.race-nav-zone + div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] > button[kind="primary"] {
    background-color: #192442 !important; border: 1.5px solid #192442 !important; color: #ffffff !important;
}
.venue-nav-zone + div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] > button p,
.race-nav-zone + div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] > button p {
    font-size: 0.92rem !important; font-weight: 700 !important; white-space: nowrap !important;
}

/* レースヘッダーバナー（グレード別カラー） */
.race-banner {
    background: linear-gradient(135deg, #1e293b 0%, #334155 60%, #0f172a 100%);
    color: #ffffff; border-radius: 12px; padding: 18px 24px;
    display: flex; justify-content: space-between; align-items: center;
    margin-top: 6px; margin-bottom: 18px; box-shadow: 0 4px 12px rgba(15, 23, 42, 0.22);
}
.race-banner-g1 {
    background: linear-gradient(135deg, #fef08a 0%, #facc15 32%, #eab308 68%, #ca8a04 100%) !important;
    color: #1c1917 !important;
    border: 2px solid #fef9c3 !important;
    box-shadow: 0 6px 20px rgba(234, 179, 8, 0.45) !important;
}
.race-banner-g1 .race-time { color: #713f12 !important; font-weight: 700 !important; }
.race-banner-g1 .race-name-main { color: #1c1917 !important; text-shadow: 0 1px 0 rgba(255,255,255,0.55); }
.race-banner-g1 .race-meta-row { color: #292524 !important; font-weight: 700 !important; }
.race-banner-g1 .cond-badge { background-color: #1c1917 !important; color: #fde047 !important; }
.race-banner-g2 {
    background: linear-gradient(135deg, #881337 0%, #be123c 55%, #4c0519 100%) !important;
    color: #ffffff !important;
    border: 1.5px solid #fda4af !important;
    box-shadow: 0 4px 14px rgba(190, 18, 60, 0.32) !important;
}
.race-banner-g3 {
    background: linear-gradient(135deg, #065f46 0%, #047857 55%, #022c22 100%) !important;
    color: #ffffff !important;
    border: 1.5px solid #6ee7b7 !important;
    box-shadow: 0 4px 14px rgba(4, 120, 87, 0.30) !important;
}
.race-banner-listed {
    background: linear-gradient(135deg, #4a154b 0%, #611f54 60%, #3b123c 100%) !important;
    color: #ffffff !important;
    box-shadow: 0 4px 12px rgba(74, 21, 75, 0.25) !important;
}
.race-banner-hurdle {
    background: linear-gradient(135deg, #14532d 0%, #166534 55%, #052e16 100%) !important;
    color: #ffffff !important;
    border: 1.5px solid #86efac !important;
    box-shadow: 0 4px 14px rgba(22, 101, 52, 0.30) !important;
}

.grade-pill-g1 {
    background: linear-gradient(135deg, #1c1917 0%, #44403c 100%);
    color: #fde047; border: 1.5px solid #fef08a;
    font-size: 0.78rem; font-weight: 900; padding: 2px 10px; border-radius: 6px; letter-spacing: 0.06em;
}
.grade-pill-g2 {
    background-color: #ffe4e6; color: #9f1239;
    font-size: 0.78rem; font-weight: 900; padding: 2px 10px; border-radius: 6px;
}
.grade-pill-g3 {
    background-color: #d1fae5; color: #065f46;
    font-size: 0.78rem; font-weight: 900; padding: 2px 10px; border-radius: 6px;
}
.grade-pill-hurdle {
    background-color: #dcfce7; color: #166534;
    font-size: 0.78rem; font-weight: 900; padding: 2px 10px; border-radius: 6px;
}

.race-title-row { display: flex; align-items: center; gap: 12px; margin-bottom: 4px; flex-wrap: wrap; }
.race-venue-r { font-size: 1.25rem; font-weight: 800; }
.race-time { font-size: 0.88rem; color: #e2e8f0; }
.race-name-main { font-size: 1.48rem; font-weight: 900; margin: 2px 0 8px 0; letter-spacing: 0.02em; }
.race-meta-row { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; font-size: 0.85rem; }
.cond-badge { background-color: #fde68a; color: #78350f; font-weight: 700; padding: 2px 8px; border-radius: 4px; }
.status-badge { background-color: #ecfdf5; color: #047857; border: 1px solid #10b981; font-weight: 700; padding: 2px 10px; border-radius: 5px; font-size: 0.78rem; }

.ring-group { display: flex; gap: 14px; }
.ring-circle {
    width: 68px; height: 68px; border-radius: 50%; background: rgba(20, 12, 28, 0.78);
    display: flex; flex-direction: column; justify-content: center; align-items: center;
    box-shadow: inset 0 0 8px rgba(0,0,0,0.45);
}
.ring-orange { border: 3.5px solid #f59e0b; }
.ring-green { border: 3.5px solid #10b981; }
.ring-red { border: 3.5px solid #ef4444; }
.ring-blue { border: 3.5px solid #60a5fa; }
.ring-slate { border: 3.5px solid #94a3b8; }
.ring-num-orange { font-size: 1.2rem; font-weight: 800; color: #fbbf24; line-height: 1.1; }
.ring-num-green { font-size: 1.2rem; font-weight: 800; color: #34d399; line-height: 1.1; }
.ring-num-red { font-size: 1.2rem; font-weight: 900; color: #f87171; line-height: 1.1; }
.ring-num-blue { font-size: 1.2rem; font-weight: 900; color: #93c5fd; line-height: 1.1; }
.ring-num-slate { font-size: 1.2rem; font-weight: 800; color: #cbd5e1; line-height: 1.1; }

/* トップページ切替タブバー（Pythonステート管理で確実遷移） */
.main-tab-zone + div[data-testid="stHorizontalBlock"] {
    gap: 6px !important;
    margin-bottom: 12px !important;
    border-bottom: 2px solid #cbd5e1;
    padding-bottom: 8px;
}
.main-tab-zone + div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] > button {
    min-height: 40px !important;
    height: 40px !important;
    border-radius: 9px !important;
    padding: 4px 8px !important;
    transition: all 0.12s ease-in-out !important;
}
.main-tab-zone + div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] > button[kind="primary"] {
    background: linear-gradient(135deg, #192442 0%, #4a154b 100%) !important;
    border: 1.5px solid #4a154b !important;
    color: #ffffff !important;
    box-shadow: 0 2px 8px rgba(74, 21, 75, 0.25) !important;
}
.main-tab-zone + div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] > button[kind="secondary"] {
    background-color: #ffffff !important;
    border: 1.5px solid #cbd5e1 !important;
    color: #334155 !important;
}
.main-tab-zone + div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] > button[kind="secondary"]:hover {
    border-color: #192442 !important;
    background-color: #f1f5f9 !important;
}
.main-tab-zone + div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] > button p {
    font-size: 0.88rem !important;
    font-weight: 800 !important;
    white-space: nowrap !important;
}
.ring-label { font-size: 0.68rem; color: #f8fafc; margin-top: 2px; }

.mode-btn-zone + div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] > button {
    min-height: 84px !important; border-radius: 12px !important; padding: 12px 16px !important;
    transition: all 0.15s ease-in-out !important; box-shadow: 0 2px 6px rgba(0,0,0,0.08) !important;
}
.mode-btn-zone + div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] > button[kind="secondary"] {
    background-color: #ffffff !important; border: 2px solid #cbd5e1 !important; color: #1e293b !important;
}
.mode-btn-zone + div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] > button[kind="secondary"]:hover {
    border-color: #4a154b !important; background-color: #fdf4ff !important; transform: translateY(-2px);
}
.mode-btn-zone + div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] > button[kind="primary"] {
    background: linear-gradient(135deg, #192442 0%, #4a154b 100%) !important;
    border: 2.5px solid #4a154b !important; color: #ffffff !important;
    box-shadow: 0 4px 12px rgba(74, 21, 75, 0.3) !important;
}
.mode-btn-zone + div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] > button p {
    font-size: 1.45rem !important; font-weight: 800 !important; letter-spacing: 0.04em !important;
}

/* 隠しトリガー行（画面外オフスクリーン配置で完全に視覚から除外） */
div[data-testid="stElementContainer"]:has(.hidden-horse-anchor),
div[data-testid="stElementContainer"]:has(.hidden-horse-anchor) + div[data-testid="stHorizontalBlock"],
div[data-testid="stElementContainer"]:has(.hidden-horse-anchor) + div[data-testid="stElementContainer"],
div[data-testid="stHorizontalBlock"]:has(button[key*="frag_pick_h_"]) {
    position: fixed !important;
    left: -9999px !important;
    top: -9999px !important;
    width: 1px !important;
    height: 1px !important;
    min-height: 0px !important;
    overflow: hidden !important;
    opacity: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
}

.shutuba-wrapper {
    background: #ffffff; border-radius: 10px; overflow-x: auto;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06); border: 1px solid #e2e8f0; margin-bottom: 18px;
}
.shutuba-table { width: 100%; border-collapse: collapse; font-size: 0.88rem; text-align: center; }
.shutuba-table thead th {
    background-color: #192442; color: #ffffff; font-weight: 600;
    padding: 9px 6px; font-size: 0.78rem; white-space: nowrap; border-bottom: 2px solid #0f172a;
}
.shutuba-table tbody tr { border-bottom: 1px solid #e2e8f0; transition: background-color 0.15s; }
.shutuba-table tbody tr:hover { filter: brightness(0.97); }
.row-rank-1 { background-color: #fdf2f2; }
.row-rank-2 { background-color: #fff8eb; }
.row-rank-3 { background-color: #f8fafc; }
.row-selected { background-color: #eff6ff !important; box-shadow: inset 4px 0 0 #2563eb; }
.shutuba-table td { padding: 8px 6px; vertical-align: middle; }

.waku-badge {
    display: inline-flex; align-items: center; justify-content: center;
    width: 28px; height: 28px; border-radius: 50%; font-weight: 800;
    font-size: 0.86rem; box-shadow: 0 1px 2px rgba(0,0,0,0.18);
}
.waku-1 { background: #ffffff; color: #111827; border: 1.5px solid #9ca3af; }
.waku-2 { background: #1f2937; color: #ffffff; }
.waku-3 { background: #dc2626; color: #ffffff; }
.waku-4 { background: #2563eb; color: #ffffff; }
.waku-5 { background: #eab308; color: #111827; }
.waku-6 { background: #16a34a; color: #ffffff; }
.waku-7 { background: #f97316; color: #ffffff; }
.waku-8 { background: #ec4899; color: #ffffff; }

.mark-badge { font-weight: 900; font-size: 1.02rem; color: #dc2626; }
.pop-tag { font-size: 0.70rem; color: #2563eb; font-weight: 600; line-height: 1.1; }
.odds-val { font-size: 0.98rem; font-weight: 800; color: #111827; line-height: 1.2; }

.horse-cell { text-align: left !important; padding-left: 10px !important; white-space: nowrap; }
.horse-title { font-weight: 800; font-size: 0.93rem; color: #1d4ed8; line-height: 1.25; }
.horse-link { color: #1d4ed8 !important; text-decoration: none !important; cursor: pointer; }
.horse-link:hover { text-decoration: underline !important; color: #1e40af !important; }
.jockey-sub { font-size: 0.74rem; color: #64748b; margin-top: 2px; }

/* 4段階塗りつぶしシグナルバッジ（軸 → 複勝圏 → 紐候補 → 様子見） */
.sig-axis { background-color: #dc2626; color: #ffffff; font-weight: 800; font-size: 0.74rem; padding: 3px 10px; border-radius: 5px; display: inline-block; white-space: nowrap; min-width: 56px; text-align: center; }
.sig-place { background-color: #f97316; color: #ffffff; font-weight: 800; font-size: 0.74rem; padding: 3px 10px; border-radius: 5px; display: inline-block; white-space: nowrap; min-width: 56px; text-align: center; }
.sig-himo { background-color: #2563eb; color: #ffffff; font-weight: 800; font-size: 0.74rem; padding: 3px 10px; border-radius: 5px; display: inline-block; white-space: nowrap; min-width: 56px; text-align: center; }
.sig-wait { background-color: #64748b; color: #ffffff; font-weight: 700; font-size: 0.74rem; padding: 3px 10px; border-radius: 5px; display: inline-block; white-space: nowrap; min-width: 56px; text-align: center; }

.conf-s { color: #dc2626; font-weight: 900; font-size: 1.02rem; }
.conf-a { color: #dc2626; font-weight: 800; font-size: 0.98rem; }
.conf-b { color: #d97706; font-weight: 800; font-size: 0.92rem; }
.conf-none { color: #94a3b8; font-weight: 600; }

.ability-wrap { display: inline-flex; align-items: center; gap: 6px; justify-content: center; }
.ability-num { font-weight: 800; font-size: 0.88rem; min-width: 34px; text-align: right; }
.bar-bg { width: 48px; height: 7px; background-color: #e2e8f0; border-radius: 4px; overflow: hidden; }
.bar-fill { height: 100%; border-radius: 4px; }

.prob-hot { color: #dc2626; font-weight: 800; }
.prob-warm { color: #ea580c; font-weight: 700; }
.prob-norm { color: #1e293b; font-weight: 600; }

.bet-card {
    background: #ffffff; border-left: 5px solid #4a154b; border-radius: 8px;
    padding: 14px 18px; margin-top: 10px; margin-bottom: 12px; box-shadow: 0 2px 6px rgba(0,0,0,0.06);
}
.bet-card-title { font-size: 1.04rem; font-weight: 800; color: #192442; margin-bottom: 8px; }
.horse-chip {
    display: inline-block; background: #f1f5f9; border: 1px solid #cbd5e1; border-radius: 6px;
    padding: 3px 10px; margin: 2px 5px 2px 0; font-weight: 700; font-size: 0.86rem; color: #0f172a;
}
.horse-chip-axis { background: #fef2f2; border-color: #fca5a5; color: #b91c1c; }

.highlight-card {
    background: #ffffff; border-left: 5px solid #192442; border-radius: 10px;
    padding: 16px 20px; margin-top: 6px; margin-bottom: 20px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06); border: 1px solid #e2e8f0; border-left: 5px solid #192442;
}
.highlight-title {
    font-size: 1.02rem; font-weight: 800; color: #192442; margin-bottom: 6px;
}
.highlight-body {
    font-size: 0.94rem; color: #334155; line-height: 1.65; margin: 0;
}

.help-card {
    background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px;
    padding: 18px 22px; margin-bottom: 16px; box-shadow: 0 2px 6px rgba(0,0,0,0.05);
}
.help-card h4 { color: #192442; margin-top: 0; margin-bottom: 10px; padding-bottom: 6px; border-bottom: 2px solid #4a154b; font-weight: 800; }
.help-table { width: 100%; border-collapse: collapse; font-size: 0.88rem; margin-top: 8px; }
.help-table th { background-color: #f1f5f9; color: #192442; text-align: left; padding: 8px 12px; border: 1px solid #cbd5e1; width: 24%; }
.help-table td { padding: 8px 12px; border: 1px solid #e2e8f0; color: #334155; line-height: 1.5; }

/* スマホ表示時のボタン横並び・グリッド化 */
@media (max-width: 768px) {
    .main-tab-zone + div[data-testid="stHorizontalBlock"] {
        display: grid !important;
        grid-template-columns: repeat(3, 1fr) !important;
        gap: 6px !important;
    }
    .main-tab-zone + div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
        width: 100% !important;
        min-width: 0 !important;
        flex: unset !important;
    }
    .main-tab-zone + div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] > button p {
        font-size: 0.76rem !important;
    }
    /* 会場ボタン（中山・中京・阪神・最新更新）を横並び */
    .venue-nav-zone + div[data-testid="stHorizontalBlock"] {
        display: grid !important;
        grid-template-columns: repeat(4, 1fr) !important;
        gap: 6px !important;
    }
    /* レース番号（←前R・1R〜12R・次R→）を4列グリッド */
    .race-nav-zone + div[data-testid="stHorizontalBlock"] {
        display: grid !important;
        grid-template-columns: repeat(4, 1fr) !important;
        gap: 6px !important;
    }
    /* 買い目モード（200円/300円/500円/2000円）を2×2グリッド */
    .mode-btn-zone + div[data-testid="stHorizontalBlock"] {
        display: grid !important;
        grid-template-columns: repeat(2, 1fr) !important;
        gap: 8px !important;
    }
    /* 各カラムの幅制限を解除 */
    .venue-nav-zone + div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"],
    .race-nav-zone + div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"],
    .mode-btn-zone + div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
        width: 100% !important;
        min-width: 0 !important;
        flex: unset !important;
    }
    /* スマホ用にボタン文字と余白を少しコンパクト化 */
    .venue-nav-zone + div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] > button,
    .race-nav-zone + div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] > button {
        padding: 2px 4px !important;
        min-height: 36px !important;
        height: 36px !important;
    }
    .venue-nav-zone + div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] > button p,
    .race-nav-zone + div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] > button p {
        font-size: 0.80rem !important;
    }
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifact(model_mtime: float):
    return train_model.load_model_artifact("models/keiba_lgbm.pkl")


@st.cache_data(ttl=3600)
def load_tuned_strategy(cfg_mtime: float) -> dict:
    """08_backtest_and_tune.py が生成した最適買い目設定があれば自動読み込みする"""
    cfg_path = os.path.join("models", "tuned_strategy.json")
    default_cfg = {
        "ai_weight": 0.75,
        "place_blend": 0.50,
        "max_axis_odds": 20.0,
        "ev_threshold": 1.15,
        "is_tuned": False,
    }
    if not os.path.exists(cfg_path):
        return default_cfg
    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return {
            "ai_weight": float(raw.get("ai_weight", 0.75)),
            "place_blend": float(raw.get("place_blend", 0.50)),
            "max_axis_odds": float(raw.get("max_axis_odds", 20.0)),
            "ev_threshold": float(raw.get("ev_threshold", 1.15)),
            "is_tuned": True,
        }
    except Exception:
        return default_cfg


def get_effective_ai_weight(
    base_weight: float,
    race_title: str,
    surface: str = "",
    auto_adjust: bool = True,
) -> tuple[float, str]:
    """
    レース種別に応じて AI独自度 (ai_weight) を自動補正する。
    ・1,705レース検証および実戦結果に基づき、後半に集中する重賞・OP・特別戦や
      上級条件戦ほど市場オッズの比重を高めて大崩れを防ぐ。
    戻り値: (適用するai_weight, 画面表示用の補正ラベル)
    """
    w = float(base_weight)
    if not auto_adjust:
        return w, ""

    title = str(race_title or "").strip()
    surf = str(surface or "").strip()

    if "障" in surf or "障害" in title:
        eff_w = min(w, 0.40)
        return eff_w, "障害戦補正"
    if "新馬" in title:
        eff_w = min(w, 0.30)
        return eff_w, "新馬戦補正"
    if "未勝利" in title:
        eff_w = min(w, 0.30)
        return eff_w, "未勝利補正"

    # 重賞（G1〜G3）・OP・L・ハンデ戦：対数線形ブレンド前提で35%上限（1番人気固定を防ぎつつ大穴暴走も抑制）
    if re.search(
        r"[\(（\[]\s*(?:J\.?\s*)?G\s*[123ⅠⅡⅢI]\s*[\)）\]]|[\(（\[]\s*L\s*[\)）\]]|リステッド|オープン|\(OP\)|ハンデ",
        title,
        re.IGNORECASE,
    ):
        eff_w = min(w, 0.35)
        return eff_w, "重賞・OP補正"

    # 特別戦（9〜12Rの〇〇S・〇〇特別・〇〇賞・〇〇杯）：35%上限
    if re.search(r"(?:特別|ステークス|賞|杯|S)$", title):
        eff_w = min(w, 0.35)
        return eff_w, "特別戦補正"

    # 2勝・3勝クラス：38%上限
    if ("2勝" in title) or ("3勝" in title):
        eff_w = min(w, 0.38)
        return eff_w, "上級条件補正"

    # 1勝クラス・その他条件戦：40%上限
    eff_w = min(w, 0.40)
    if eff_w < w - 1e-6:
        return eff_w, "条件戦補正"
    return w, ""


@st.cache_data(ttl=180, show_spinner=False)
def _cached_fetch_race_list(date_str: str) -> list[dict]:
    return shutuba_scraper.fetch_race_list_by_date(date_str)


@st.cache_data(ttl=180, show_spinner=False)
def _cached_fetch_shutuba_and_odds(race_id: str, date_str: str) -> dict:
    return shutuba_scraper.fetch_shutuba_and_odds(race_id=race_id, date_str=date_str)


@st.cache_data(ttl=300, show_spinner=False)
def _cached_find_nearest_race_day(base_date_str: str) -> tuple[str, list[dict]]:
    """指定日にJRA開催があればその日を、なければ直近の開催日を自動検出して返す"""
    try:
        base_dt = datetime.strptime(str(base_date_str)[:10], "%Y-%m-%d").date()
    except Exception:
        base_dt = date.today()

    # 木・金曜は週末の出馬表公開を優先確認、それ以外は直前の土日開催を優先確認
    if base_dt.weekday() in (3, 4):
        offsets = [0, 1, 2, -1, -2, -3, -4, -5, -6, -7]
    else:
        offsets = [0, -1, -2, -3, -4, -5, -6, -7, 1, 2]

    for off in offsets:
        cand_s = (base_dt + timedelta(days=off)).strftime("%Y-%m-%d")
        try:
            races = shutuba_scraper.fetch_race_list_by_date(cand_s)
            if races:
                return cand_s, races
        except Exception:
            continue
    return base_dt.strftime("%Y-%m-%d"), []


@st.cache_data(ttl=3600)
def get_training_data_status(_artifact: dict | None = None, model_mtime: float = 0.0, hist_mtime: float = 0.0) -> dict:
    hist_path = "data/historical_races.csv"
    if os.path.exists(hist_path):
        try:
            df_h = pd.read_csv(hist_path, usecols=["race_id", "date", "horse_name"])
            sample_ratio = df_h["horse_name"].astype(str).str.startswith("サンプルホース").mean()
            n_races = int(df_h["race_id"].nunique())
            min_d = str(df_h["date"].min())
            max_d = str(df_h["date"].max())
            if sample_ratio > 0.5:
                return {
                    "is_real": False,
                    "badge": "学習元: テスト用サンプルデータ",
                    "detail": f"現在は 01_data_loader.py で生成した仮想データ（{n_races:,}レース / {min_d} 〜 {max_d}）で学習しています。",
                }
            return {
                "is_real": True,
                "badge": f"学習元: JRA実データ ({n_races:,}R)",
                "detail": f"実際のJRA過去レース結果（{n_races:,}レース / 期間: {min_d} 〜 {max_d}）を使用して学習しています。",
            }
        except Exception:
            pass

    if _artifact and isinstance(_artifact, dict):
        jockeys = [str(j) for j in _artifact.get("category_maps", {}).get("jockey_id", [])]
        real_jockeys = [
            j for j in jockeys
            if not j.startswith("JOCKEY_") and j not in ("UNKNOWN_J", "UNKNOWN", "nan", "")
        ]
        n_r = _artifact.get("n_races")
        if len(real_jockeys) >= 20 or (n_r is not None and int(n_r) > 0):
            badge_txt = f"学習元: JRA実データ ({int(n_r):,}R)" if n_r else "学習元: JRA実データモデル適用中"
            detail_txt = (
                f"実際のJRA過去レース結果（{int(n_r):,}レース）で学習済みのモデル（models/keiba_lgbm.pkl）を使用して予測しています。"
                if n_r
                else "実際のJRA過去レース結果で学習済みのモデル（models/keiba_lgbm.pkl）を使用して予測しています。"
            )
            return {
                "is_real": True,
                "badge": badge_txt,
                "detail": detail_txt,
            }

    return {
        "is_real": False,
        "badge": "学習データ未確認",
        "detail": "models/keiba_lgbm.pkl または data/historical_races.csv を確認してください。",
    }


def load_race_into_session(
    race_item: dict,
    date_str: str,
    force_refresh: bool = False,
    keep_detail_horse: bool = False,
    preloaded_bundle: dict | None = None,
    switch_to_main: bool = False,
):
    """指定されたレースの出馬表と全オッズを取得してセッションに反映"""
    if preloaded_bundle is not None and not force_refresh:
        bundle = preloaded_bundle
    elif force_refresh:
        _cached_fetch_shutuba_and_odds.clear()
        bundle = shutuba_scraper.fetch_shutuba_and_odds(
            race_id=race_item["race_id"],
            date_str=date_str,
        )
    else:
        bundle = _cached_fetch_shutuba_and_odds(
            race_id=race_item["race_id"],
            date_str=date_str,
        )
    rl_cache_day = st.session_state.setdefault("rl_bundle_cache", {}).setdefault(str(date_str)[:10], {})
    rl_cache_day[str(race_item["race_id"])] = bundle
    race_list_view.store_shared_bundle(date_str, str(race_item["race_id"]), bundle)
    scraped_df = bundle["shutuba_df"].copy()
    os.makedirs("data", exist_ok=True)
    scraped_df.to_csv("data/upcoming_race.csv", index=False)

    st.session_state["active_race_df"] = scraped_df
    st.session_state["auto_pair_odds_df"] = bundle["pair_odds_df"]
    st.session_state["auto_exacta_odds_df"] = bundle["exacta_odds_df"]
    st.session_state["auto_trio_odds_df"] = bundle["trio_odds_df"]
    st.session_state["selected_venue"] = race_item["venue"]
    st.session_state["selected_race_id"] = race_item["race_id"]
    st.session_state["odds_status_label"] = (
        "全券種実オッズ取得済"
        if bundle["has_real_multi"]
        else ("単勝実オッズ取得済" if bundle["has_real_win"] else "発売前仮オッズ")
    )
    if not keep_detail_horse:
        st.session_state["selected_detail_horse"] = None
    if switch_to_main:
        st.session_state["active_tab"] = "レース予想・買い目"
        st.session_state["scroll_to_top"] = True


def _detect_banner_grade_style(race_title: str, is_hurdle: bool = False) -> tuple[str, str]:
    """レース名・障害フラグからグレードを判定し、(追加CSSクラス, グレードバッジHTML) を返す"""
    t = str(race_title or "")
    if re.search(r"[\(（\[]\s*J\.?\s*G\s*1\s*[\)）\]]|[\(（\[]\s*G\s*[1ⅠI]\s*[\)）\]]", t, re.IGNORECASE):
        pill_txt = "J.G1 SPECIAL" if is_hurdle else "G1 SPECIAL"
        return "race-banner race-banner-g1", f'<span class="grade-pill-g1">{pill_txt}</span>'
    if re.search(r"[\(（\[]\s*J\.?\s*G\s*2\s*[\)）\]]|[\(（\[]\s*G\s*[2Ⅱ]\s*[\)）\]]", t, re.IGNORECASE):
        pill_txt = "J.G2" if is_hurdle else "G2"
        return "race-banner race-banner-g2", f'<span class="grade-pill-g2">{pill_txt}</span>'
    if re.search(r"[\(（\[]\s*J\.?\s*G\s*3\s*[\)）\]]|[\(（\[]\s*G\s*[3Ⅲ]\s*[\)）\]]", t, re.IGNORECASE):
        pill_txt = "J.G3" if is_hurdle else "G3"
        return "race-banner race-banner-g3", f'<span class="grade-pill-g3">{pill_txt}</span>'
    if is_hurdle:
        return "race-banner race-banner-hurdle", '<span class="grade-pill-hurdle">障害戦</span>'
    if re.search(r"[\(（\[]\s*L\s*[\)）\]]|オープン|ステークス|S$", t.strip()):
        return "race-banner race-banner-listed", ""
    return "race-banner", ""


def build_race_highlight_text(
    df_sorted: pd.DataFrame,
    surface_short: str,
    dist_i: int,
    ev_th: float,
) -> str:
    """AIの算出データから約100文字のレース見どころ文を即時生成する"""
    n_horses = len(df_sorted)
    if n_horses == 0:
        return "出走データを確認中です。"

    top1 = df_sorted.iloc[0]
    n1 = str(top1["horse_name"])
    p1 = float(top1["pred_place_pct"])
    o1 = float(top1["win_odds"])

    if n_horses >= 2:
        top2 = df_sorted.iloc[1]
        n2 = str(top2["horse_name"])
        p2 = float(top2["pred_place_pct"])
    else:
        n2, p2 = "", 0.0

    p3 = float(df_sorted.iloc[2]["pred_place_pct"]) if n_horses >= 3 else 0.0

    if p1 - p2 >= 10.0:
        core_txt = f"◎{n1}（3着内率{p1:.0f}%）が抜けた評価で軸として最有力。"
    elif n2 and (p2 - p3 >= 7.0):
        core_txt = f"◎{n1}と○{n2}の上位2頭がリードする2強ムード。"
    else:
        core_txt = f"◎{n1}を中心に上位が拮抗する混戦模様。"

    sub_df = df_sorted.iloc[2:7] if n_horses > 2 else df_sorted.iloc[0:0]
    ev_cands = sub_df[(sub_df["単勝期待値(EV)"] >= ev_th) & (sub_df["win_odds"] >= 6.0)]
    if not ev_cands.empty:
        best_hole = ev_cands.sort_values("単勝期待値(EV)", ascending=False).iloc[0]
        hole_txt = f"妙味十分の{str(best_hole['horse_name'])}（EV{float(best_hole['単勝期待値(EV)']):.2f}）の絡みで高配当も。"
    elif o1 >= 5.0:
        hole_txt = f"軸の{n1}が{o1:.1f}倍と妙味があり、手広く流して配当を狙いたい。"
    else:
        hole_txt = "堅実な決着が見込まれるため、相手を絞って効率よく狙いたい。"

    return f"{surface_short}{dist_i}m・{n_horses}頭立て。{core_txt}{hole_txt}"


model_path = "models/keiba_lgbm.pkl"
model_mtime = os.path.getmtime(model_path) if os.path.exists(model_path) else 0.0
artifact = load_artifact(model_mtime)
model = artifact["model"]
feature_cols = artifact["feature_cols"]
category_maps = artifact["category_maps"]
hist_mtime = os.path.getmtime("data/historical_races.csv") if os.path.exists("data/historical_races.csv") else 0.0
train_status = get_training_data_status(artifact, model_mtime, hist_mtime)

tuned_path = os.path.join("models", "tuned_strategy.json")
tuned_mtime = os.path.getmtime(tuned_path) if os.path.exists(tuned_path) else 0.0
tuned_cfg = load_tuned_strategy(tuned_mtime)

# ==============================================================================
# 起動時自動ロード：直近のJRA開催日を自動検出して全レース一覧をセット
# ==============================================================================
if not st.session_state.get("auto_boot_done"):
    today_s = date.today().strftime("%Y-%m-%d")
    with st.spinner("直近のJRA開催レースを自動検索中..."):
        try:
            boot_date, boot_races = _cached_find_nearest_race_day(today_s)
            st.session_state["fetched_race_date"] = boot_date
            st.session_state["fetched_race_list"] = boot_races
            st.session_state["last_sidebar_date"] = boot_date
            if boot_races:
                venues_b = list(dict.fromkeys(r["venue"] for r in boot_races))
                st.session_state["rl_selected_venue"] = venues_b[0]
        except Exception:
            st.session_state["fetched_race_date"] = today_s
            st.session_state["fetched_race_list"] = []
            st.session_state["last_sidebar_date"] = today_s
    st.session_state["auto_boot_done"] = True

# ==============================================================================
# サイドバー：開催日＆レース取得・設定
# ==============================================================================
st.sidebar.header("1. 開催日・データ取得")

default_date_val = date.today()
if st.session_state.get("fetched_race_date"):
    try:
        default_date_val = datetime.strptime(st.session_state["fetched_race_date"], "%Y-%m-%d").date()
    except Exception:
        default_date_val = date.today()

target_date = st.sidebar.date_input("開催日を選択", value=default_date_val)
target_date_str = target_date.strftime("%Y-%m-%d")

# 開催日を変更したら自動でその日のレース一覧へ切り替え
if target_date_str != st.session_state.get("last_sidebar_date"):
    st.session_state["last_sidebar_date"] = target_date_str
    with st.spinner(f"{target_date_str} の開催レース一覧を取得中..."):
        try:
            races_found = _cached_fetch_race_list(target_date_str)
            st.session_state["fetched_race_list"] = races_found
            st.session_state["fetched_race_date"] = target_date_str
            if races_found:
                venues_avail = list(dict.fromkeys(r["venue"] for r in races_found))
                st.session_state["rl_selected_venue"] = venues_avail[0]
        except Exception as e:
            st.sidebar.error(f"一覧取得エラー: {e}")

if st.sidebar.button("この日のレース一覧を再取得", width="stretch"):
    with st.spinner("開催レース一覧を再取得中..."):
        try:
            _cached_fetch_race_list.clear()
            races_found = _cached_fetch_race_list(target_date_str)
            st.session_state["fetched_race_list"] = races_found
            st.session_state["fetched_race_date"] = target_date_str
            st.session_state["last_sidebar_date"] = target_date_str
            if not races_found:
                st.sidebar.warning("指定日のJRA開催レースが見つかりませんでした。土日祝の日付を指定してください。")
            else:
                venues_avail = list(dict.fromkeys(r["venue"] for r in races_found))
                st.session_state["rl_selected_venue"] = venues_avail[0]
                st.rerun()
        except Exception as e:
            st.sidebar.error(f"一覧取得エラー: {e}")

race_list = st.session_state.get("fetched_race_list", [])
if race_list:
    label_to_item = {item["label"]: item for item in race_list}
    current_rid = st.session_state.get("selected_race_id")
    labels_list = list(label_to_item.keys())
    default_idx = 0
    for idx_l, item in enumerate(race_list):
        if item["race_id"] == current_rid:
            default_idx = idx_l
            break

    selected_label = st.sidebar.selectbox("対象レース（または上のボタンで選択）", labels_list, index=default_idx)
    if st.sidebar.button("選択レースの出馬表とオッズを取得", type="primary", width="stretch"):
        sel_item = label_to_item[selected_label]
        with st.spinner(f"{sel_item['venue']} {sel_item['race_num']}R を取得中..."):
            try:
                load_race_into_session(
                    sel_item,
                    st.session_state.get("fetched_race_date", target_date_str),
                    switch_to_main=True,
                )
                st.rerun()
            except Exception as e:
                st.sidebar.error(f"取得エラー: {e}")

st.sidebar.header("2. 狙い方・バランス調整")
if tuned_cfg.get("is_tuned"):
    st.sidebar.caption("※ バックテスト最適化済みの初期値を適用中")

style_options = [
    "標準バランス（実力軸＋妙味中穴）",
    "堅実重視（的中率優先）",
    "穴狙い特化（高配当EV優先）",
]
style_label = st.sidebar.radio(
    "狙い方スタイル",
    style_options,
    index=0,
)
style_map = {
    "標準バランス（実力軸＋妙味中穴）": "balanced",
    "堅実重視（的中率優先）": "solid",
    "穴狙い特化（高配当EV優先）": "upset",
}
selected_style_mode = style_map[style_label]

ai_weight = st.sidebar.slider(
    "AI独自度（低いほど実オッズの実力評価を加味）",
    min_value=0.20,
    max_value=1.00,
    value=float(np.clip(tuned_cfg.get("ai_weight", 0.75), 0.20, 1.00)),
    step=0.05,
)
auto_adjust_weight = st.sidebar.checkbox(
    "レース種別に応じてAI独自度を自動補正（新馬・未勝利など）",
    value=True,
)
dampen_foreign_jockey = st.sidebar.checkbox(
    "外国人騎手の人気先行を控えめに補正",
    value=True,
)
exclude_fav1 = st.sidebar.checkbox("単勝1番人気を軸・BOXから除外", value=False)

ev_threshold = st.sidebar.slider(
    "期待値（EV）下限",
    min_value=0.80,
    max_value=2.50,
    value=float(np.clip(tuned_cfg.get("ev_threshold", 1.15), 0.80, 2.50)),
    step=0.05,
)

# アクティブレースのタイトル・馬場情報のみ軽量取得（一覧タブ等では重い推論・ハービル計算をスキップ）
_active_src_df = st.session_state.get("active_race_df")
if isinstance(_active_src_df, pd.DataFrame) and not _active_src_df.empty:
    cur_race_title = (
        str(_active_src_df.iloc[0]["race_title"]).strip()
        if "race_title" in _active_src_df.columns and pd.notna(_active_src_df.iloc[0]["race_title"])
        else ""
    )
    cur_race_surface = (
        str(_active_src_df.iloc[0]["surface"]).strip()
        if "surface" in _active_src_df.columns and pd.notna(_active_src_df.iloc[0]["surface"])
        else ""
    )
else:
    cur_race_title = ""
    cur_race_surface = ""

eff_ai_weight, weight_note = get_effective_ai_weight(
    base_weight=ai_weight,
    race_title=cur_race_title,
    surface=cur_race_surface,
    auto_adjust=auto_adjust_weight,
)


def _compute_main_race_bundle(
    src_df: pd.DataFrame,
    pair_odds_df,
    exacta_odds_df,
    trio_odds_df,
    eff_w: float,
    place_blend_val: float,
    dampen_fj: bool,
    style_mode_val: str,
    exclude_fav1_val: bool,
    max_axis_odds_val: float,
) -> tuple[pd.DataFrame, dict]:
    """メイン予想タブ用の確率・ハービル・買い目・出走表並びを一括算出しキャッシュ可能にする"""
    r_df = race_list_view.compute_race_probabilities(
        df_in=src_df,
        artifact=artifact,
        train_model=train_model,
        eff_ai_weight=eff_w,
        place_blend=place_blend_val,
        dampen_foreign_jockey=dampen_fj,
    )

    p_df = calculate_pair_probabilities(r_df, prob_col="win_prob", pair_odds_df=pair_odds_df)
    e_df = calculate_exacta_probabilities(r_df, prob_col="win_prob", exacta_odds_df=exacta_odds_df)
    t_df = calculate_trio_probabilities(r_df, prob_col="win_prob", trio_odds_df=trio_odds_df)

    b_modes = build_budget_mode_tickets(
        horses_df=r_df,
        pairs_df=p_df,
        exacta_df=e_df,
        trio_df=t_df,
        exclude_fav1=exclude_fav1_val,
        style_mode=style_mode_val,
        max_axis_odds=max_axis_odds_val,
    )

    df_300_src = b_modes["mode_300"]["tickets_df"]
    df_200_tickets = df_300_src.head(2).copy().reset_index(drop=True)
    if not df_200_tickets.empty and "購入額(円)" in df_200_tickets.columns:
        df_200_tickets["購入額(円)"] = 100
        cost_200 = int(df_200_tickets["購入額(円)"].sum())
    else:
        cost_200 = len(df_200_tickets) * 100
    b_modes["mode_200"] = {
        "tickets_df": df_200_tickets,
        "total_cost": cost_200,
    }

    r_df["popularity"] = r_df["win_odds"].rank(method="min", ascending=True).astype(int)
    r_df["単勝期待値(EV)"] = (r_df["pred_win_pct"] / 100.0) * r_df["win_odds"]

    p_mean = r_df["pred_place_pct"].mean()
    p_std = max(r_df["pred_place_pct"].std(), 1e-6)
    r_df["ability_score"] = np.clip(50.0 + ((r_df["pred_place_pct"] - p_mean) / p_std) * 8.5, 35.0, 78.0).round(1)

    m500_ref = b_modes["mode_500"]
    score_map = dict(
        zip(
            r_df["horse_num"].astype(int),
            zip(r_df["pred_place_pct"].astype(float), r_df["pred_win_pct"].astype(float)),
        )
    )
    col1_ordered = [int(h) for h in m500_ref.get("col1", m500_ref.get("axis", []))]
    col2_raw = [int(h) for h in m500_ref.get("col2", []) if int(h) not in col1_ordered]
    col2_ordered = sorted(col2_raw, key=lambda h: score_map.get(h, (0.0, 0.0)), reverse=True)
    used_12 = set(col1_ordered) | set(col2_ordered)
    extra_c3_ordered = [int(h) for h in m500_ref.get("col3", m500_ref.get("followers", [])) if int(h) not in used_12]
    used_nums = used_12 | set(extra_c3_ordered)
    rest_ordered = sorted(
        [int(h) for h in r_df["horse_num"].astype(int).tolist() if int(h) not in used_nums],
        key=lambda h: score_map.get(h, (0.0, 0.0)),
        reverse=True,
    )
    display_order = col1_ordered + col2_ordered + extra_c3_ordered + rest_ordered
    order_rank_map = {h: idx for idx, h in enumerate(display_order)}

    r_df["_disp_ord"] = r_df["horse_num"].astype(int).map(order_rank_map)
    r_df = r_df.sort_values("_disp_ord", ascending=True).drop(columns=["_disp_ord"]).reset_index(drop=True)
    r_df["ai_rank"] = np.arange(1, len(r_df) + 1)

    mark_map: dict[int, str] = {}
    top5_marks = ["◎", "○", "▲", "△", "☆"]
    for idx_m, h_m in enumerate((col1_ordered + col2_ordered + extra_c3_ordered)[:5]):
        mark_map[h_m] = top5_marks[idx_m]
    r_df["印"] = r_df["horse_num"].astype(int).map(lambda h: mark_map.get(h, "--"))

    sigs, confs = [], []
    for row in r_df.itertuples(index=False):
        rank = int(row.ai_rank)
        win_p = float(row.pred_win_pct)
        if rank == 1:
            sig = '<span class="sig-axis">軸</span>'
        elif rank in (2, 3):
            sig = '<span class="sig-place">複勝圏</span>'
        elif rank in (4, 5, 6):
            sig = '<span class="sig-himo">紐候補</span>'
        else:
            sig = '<span class="sig-wait">様子見</span>'

        if rank == 1 and win_p >= 22.0:
            conf = '<span class="conf-s">S</span>'
        elif rank == 1 or (rank == 2 and win_p >= 14.0):
            conf = '<span class="conf-a">A</span>'
        elif rank <= 3 and win_p >= 9.0:
            conf = '<span class="conf-b">B</span>'
        else:
            conf = '<span class="conf-none">-</span>'
        sigs.append(sig)
        confs.append(conf)
    r_df["signal_html"] = sigs
    r_df["conf_html"] = confs
    return r_df, b_modes


# ==============================================================================
# トップナビゲーションバー
# ==============================================================================
data_pill_cls = "nav-pill-real" if train_status["is_real"] else "nav-pill-warn"
style_short_badge = style_label.split("（")[0]
badge_esc = html.escape(train_status["badge"])
style_esc = html.escape(style_short_badge)
weight_badge_txt = (
    f"AI独自度: {int(eff_ai_weight * 100)}%（{weight_note}）"
    if weight_note
    else f"AI独自度: {int(eff_ai_weight * 100)}%"
)
weight_badge_esc = html.escape(weight_badge_txt)
navbar_html = (
    '<div class="top-navbar">'
    '<div class="brand">ウマゴリズム</div>'
    '<div class="nav-badges">'
    f'<span class="{data_pill_cls}">{badge_esc}</span>'
    f'<span class="nav-pill">方針: {style_esc}</span>'
    f'<span class="nav-pill">{weight_badge_esc}</span>'
    '</div>'
    '</div>'
)
st.markdown(navbar_html, unsafe_allow_html=True)

TAB_OPTIONS = [
    "レース一覧",
    "レース予想・買い目",
    "本日の勝負レース",
    "WIN5 期待値予想",
    "戦績・回収率",
    "ヘルプ・算出ロジック解説",
]
if st.session_state.get("active_tab") not in TAB_OPTIONS:
    st.session_state["active_tab"] = "レース一覧"

def _set_active_tab_cb(tab_name: str):
    st.session_state["active_tab"] = tab_name


st.markdown('<div class="main-tab-zone"></div>', unsafe_allow_html=True)
nav_tab_cols = st.columns([0.95, 1.30, 1.20, 1.25, 1.00, 1.45])
for idx_tb, tb_name in enumerate(TAB_OPTIONS):
    with nav_tab_cols[idx_tb]:
        st.button(
            tb_name,
            key=f"main_nav_tab_{idx_tb}",
            type="primary" if st.session_state["active_tab"] == tb_name else "secondary",
            width="stretch",
            on_click=_set_active_tab_cb,
            args=(tb_name,),
        )

active_tab = st.session_state["active_tab"]

# ==============================================================================
# タブ1：メインの予想・買い目画面
# ==============================================================================
if active_tab == "レース予想・買い目":
    if "active_race_df" in st.session_state and isinstance(st.session_state["active_race_df"], pd.DataFrame) and not st.session_state["active_race_df"].empty:
        _raw_race_df = st.session_state["active_race_df"].copy()
    else:
        _raw_race_df = pd.read_csv("data/upcoming_race.csv")

    pair_odds_df = st.session_state.get("auto_pair_odds_df")
    exacta_odds_df = st.session_state.get("auto_exacta_odds_df")
    trio_odds_df = st.session_state.get("auto_trio_odds_df")

    _r0_raw = _raw_race_df.iloc[0]
    _m_title = str(_r0_raw["race_title"]).strip() if "race_title" in _raw_race_df.columns and pd.notna(_r0_raw["race_title"]) else ""
    _m_surf = str(_r0_raw["surface"]).strip() if "surface" in _raw_race_df.columns and pd.notna(_r0_raw["surface"]) else ""
    eff_ai_weight, weight_note = get_effective_ai_weight(
        base_weight=ai_weight,
        race_title=_m_title,
        surface=_m_surf,
        auto_adjust=auto_adjust_weight,
    )

    _odds_sig = tuple(np.round(pd.to_numeric(_raw_race_df["win_odds"], errors="coerce").fillna(25.0).to_numpy(dtype=float), 2).tolist()) if "win_odds" in _raw_race_df.columns else ()
    _main_sig = (
        str(_r0_raw.get("race_id", "")),
        len(_raw_race_df),
        _odds_sig,
        round(float(eff_ai_weight), 3),
        round(float(np.clip(tuned_cfg.get("place_blend", 0.50), 0.0, 1.0)), 3),
        bool(dampen_foreign_jockey),
        str(selected_style_mode),
        bool(exclude_fav1),
        round(float(tuned_cfg.get("max_axis_odds", 20.0)), 1),
        round(float(model_mtime), 1),
        id(pair_odds_df),
        id(exacta_odds_df),
        id(trio_odds_df),
    )
    _main_cache = st.session_state.setdefault("main_race_calc_cache", {})
    if _main_sig in _main_cache:
        race_df, budget_modes = _main_cache[_main_sig]
    else:
        race_df, budget_modes = _compute_main_race_bundle(
            src_df=_raw_race_df,
            pair_odds_df=pair_odds_df,
            exacta_odds_df=exacta_odds_df,
            trio_odds_df=trio_odds_df,
            eff_w=eff_ai_weight,
            place_blend_val=float(np.clip(tuned_cfg.get("place_blend", 0.50), 0.0, 1.0)),
            dampen_fj=dampen_foreign_jockey,
            style_mode_val=selected_style_mode,
            exclude_fav1_val=exclude_fav1,
            max_axis_odds_val=float(tuned_cfg.get("max_axis_odds", 20.0)),
        )
        if len(_main_cache) >= 24:
            _main_cache.clear()
        _main_cache[_main_sig] = (race_df, budget_modes)

    r_info = race_df.iloc[0]
    race_id_str = str(r_info.get("race_id", "202605050811"))
    race_num_int = int(race_id_str[-2:]) if len(race_id_str) >= 2 and race_id_str[-2:].isdigit() else 11
    race_num_label = f"{race_num_int}R"
    current_venue = str(r_info["venue"])
    current_date_str = st.session_state.get("fetched_race_date", str(r_info["date"]))

    # ==========================================================================
    # 開催馬場選択ボタンバー ＋ レース移動ボタンバー
    # ==========================================================================
    fetched_list = st.session_state.get("fetched_race_list", [])
    if fetched_list:
        venues_in_day = list(dict.fromkeys(item["venue"] for item in fetched_list))
        active_venue = st.session_state.get("selected_venue", current_venue)
        if active_venue not in venues_in_day:
            active_venue = venues_in_day[0]

        st.markdown('<div class="venue-nav-zone"></div>', unsafe_allow_html=True)
        v_cols = st.columns(len(venues_in_day) + 2)
        with v_cols[0]:
            st.button(
                "← 一覧",
                key="btn_back_to_list",
                type="secondary",
                width="stretch",
                on_click=_set_active_tab_cb,
                args=("レース一覧",),
            )
        for idx_v, v_name in enumerate(venues_in_day):
            with v_cols[idx_v + 1]:
                is_active_v = (v_name == active_venue)
                if st.button(
                    v_name,
                    key=f"btn_venue_{v_name}",
                    type="primary" if is_active_v else "secondary",
                    width="stretch",
                ):
                    st.session_state["selected_venue"] = v_name
                    v_races = [r for r in fetched_list if r["venue"] == v_name]
                    target_r = next(
                        (r for r in v_races if r["race_num"] == race_num_int),
                        next((r for r in v_races if r["race_num"] == 11), v_races[0]),
                    )
                    with st.spinner(f"{v_name} {target_r['race_num']}R を読み込み中..."):
                        try:
                            load_race_into_session(target_r, current_date_str)
                            st.rerun()
                        except Exception as e:
                            st.error(f"取得エラー: {e}")

        with v_cols[-1]:
            if st.button("最新更新", key="btn_refresh_odds", type="secondary", width="stretch"):
                cur_item = next((r for r in fetched_list if r["race_id"] == race_id_str), None)
                if cur_item:
                    with st.spinner("最新オッズを再取得中..."):
                        try:
                            load_race_into_session(cur_item, current_date_str, force_refresh=True, keep_detail_horse=True)
                            st.rerun()
                        except Exception as e:
                            st.error(f"更新エラー: {e}")

        venue_races = sorted(
            [r for r in fetched_list if r["venue"] == active_venue],
            key=lambda x: x["race_num"],
        )
        if venue_races:
            cur_idx_in_v = next(
                (i for i, r in enumerate(venue_races) if r["race_id"] == race_id_str),
                0,
            )
            st.markdown('<div class="race-nav-zone"></div>', unsafe_allow_html=True)
            nav_cols = st.columns([1.4] + [1.0] * len(venue_races) + [1.4])

            with nav_cols[0]:
                prev_disabled = (cur_idx_in_v <= 0)
                if st.button("← 前R", key="btn_prev_race", disabled=prev_disabled, width="stretch"):
                    target_r = venue_races[cur_idx_in_v - 1]
                    with st.spinner(f"{active_venue} {target_r['race_num']}R を取得中..."):
                        try:
                            load_race_into_session(target_r, current_date_str)
                            st.rerun()
                        except Exception as e:
                            st.error(f"取得エラー: {e}")

            for idx_r, r_item in enumerate(venue_races):
                with nav_cols[idx_r + 1]:
                    is_cur_r = (r_item["race_id"] == race_id_str)
                    is_h = bool(r_item.get("is_hurdle")) or ("障害" in str(r_item.get("race_title", "")))
                    r_btn_label = f"{r_item['race_num']}R(障)" if is_h else f"{r_item['race_num']}R"
                    if st.button(
                        r_btn_label,
                        key=f"btn_rnum_{r_item['race_id']}",
                        type="primary" if is_cur_r else "secondary",
                        width="stretch",
                    ):
                        if not is_cur_r:
                            with st.spinner(f"{active_venue} {r_item['race_num']}R を取得中..."):
                                try:
                                    load_race_into_session(r_item, current_date_str)
                                    st.rerun()
                                except Exception as e:
                                    st.error(f"取得エラー: {e}")

            with nav_cols[-1]:
                next_disabled = (cur_idx_in_v >= len(venue_races) - 1)
                if st.button("次R →", key="btn_next_race", disabled=next_disabled, width="stretch"):
                    target_r = venue_races[cur_idx_in_v + 1]
                    with st.spinner(f"{active_venue} {target_r['race_num']}R を取得中..."):
                        try:
                            load_race_into_session(target_r, current_date_str)
                            st.rerun()
                        except Exception as e:
                            st.error(f"取得エラー: {e}")
    else:
        st.markdown('<div class="venue-nav-zone"></div>', unsafe_allow_html=True)
        q_c1, q_c2 = st.columns([2, 3])
        with q_c1:
            if st.button("本日の開催馬場一覧を読み込む", type="primary", width="stretch"):
                today_s = date.today().strftime("%Y-%m-%d")
                with st.spinner("開催馬場一覧を取得中..."):
                    try:
                        races_found = _cached_fetch_race_list(today_s)
                        st.session_state["fetched_race_list"] = races_found
                        st.session_state["fetched_race_date"] = today_s
                        if races_found:
                            venues_avail = list(dict.fromkeys(r["venue"] for r in races_found))
                            v_races = [r for r in races_found if r["venue"] == venues_avail[0]]
                            default_r = next((r for r in v_races if r["race_num"] == 11), v_races[0])
                            load_race_into_session(default_r, today_s)
                            st.rerun()
                        else:
                            st.info("本日はJRA開催がありません。左サイドバーから土日祝の日付を選択してください。")
                    except Exception as e:
                        st.error(f"取得エラー: {e}")
        with q_c2:
            st.caption("※ 過去日や週末のレースを選ぶ場合は、左上の「>」からサイドバーを開いて開催日を選択してください。")

    # ==========================================================================
    # レース情報バナー
    # ==========================================================================
    raw_title_val = (
        str(r_info["race_title"]).strip()
        if "race_title" in race_df.columns and pd.notna(r_info["race_title"])
        else ""
    )
    raw_surf_str = str(r_info.get("surface", "芝"))
    is_hurdle_banner = ("障" in raw_surf_str) or ("障害" in raw_title_val)
    if is_hurdle_banner:
        surface_short = "障"
    elif "ダ" in raw_surf_str:
        surface_short = "ダ"
    else:
        surface_short = "芝"

    race_title_display = (
        raw_title_val
        if raw_title_val != ""
        else f"{r_info['venue']} {surface_short}{int(r_info['distance'])}m"
    )
    start_time_display = (
        f"{r_info['start_time']} 発走"
        if "start_time" in race_df.columns and pd.notna(r_info["start_time"]) and str(r_info["start_time"]).strip() != ""
        else f"{r_info['date']} 開催"
    )
    odds_badge_text = st.session_state.get("odds_status_label", "AI期待値算出済")

    race_meta = {
        "race_id": race_id_str,
        "date": str(r_info["date"]),
        "venue": str(r_info["venue"]),
        "race_num": race_num_int,
        "race_title": race_title_display,
    }

    max_ev_val = float(race_df["単勝期待値(EV)"].max())
    active_candidates = int((race_df["ai_rank"] <= 6).sum())
    race_conf_info = race_list_view.evaluate_race_confidence(
        race_df,
        raw_title=raw_title_val,
        is_hurdle=is_hurdle_banner,
        track_condition=str(r_info.get("track_condition", "良")),
        surface=raw_surf_str,
    )
    rc_grade = race_conf_info["grade"]
    rc_ring_map = {
        "S": ("ring-red", "ring-num-red"),
        "A": ("ring-orange", "ring-num-orange"),
        "B": ("ring-blue", "ring-num-blue"),
        "C": ("ring-slate", "ring-num-slate"),
    }
    rc_ring_cls, rc_num_cls = rc_ring_map.get(rc_grade, ("ring-slate", "ring-num-slate"))

    banner_cls, grade_pill_html = _detect_banner_grade_style(race_title_display, is_hurdle=is_hurdle_banner)
    venue_esc = html.escape(str(r_info["venue"]))
    time_esc = html.escape(start_time_display)
    rtitle_esc = html.escape(race_title_display)
    cond_esc = html.escape(str(r_info["track_condition"]))
    odds_b_esc = html.escape(odds_badge_text)
    dist_i = int(r_info["distance"])

    banner_html = (
        f'<div class="{banner_cls}">'
        '<div>'
        '<div class="race-title-row">'
        f'<span class="race-venue-r">{venue_esc} {race_num_label}</span>'
        f'<span class="race-time">{time_esc}</span>'
        f'{grade_pill_html}'
        '</div>'
        f'<div class="race-name-main">{rtitle_esc}</div>'
        '<div class="race-meta-row">'
        f'<span>{surface_short} {dist_i}m</span>'
        f'<span>{len(race_df)}頭</span>'
        f'<span class="cond-badge">{surface_short}:{cond_esc}</span>'
        f'<span class="status-badge">{odds_b_esc}</span>'
        '</div>'
        '</div>'
        '<div class="ring-group">'
        f'<div class="ring-circle {rc_ring_cls}">'
        f'<span class="{rc_num_cls}">{rc_grade}</span>'
        '<span class="ring-label">信頼度</span>'
        '</div>'
        '<div class="ring-circle ring-orange">'
        f'<span class="ring-num-orange">{max_ev_val:.2f}</span>'
        '<span class="ring-label">最高EV</span>'
        '</div>'
        '<div class="ring-circle ring-green">'
        f'<span class="ring-num-green">{active_candidates}</span>'
        '<span class="ring-label">有力候補</span>'
        '</div>'
        '</div>'
        '</div>'
    )
    st.markdown(banner_html, unsafe_allow_html=True)

    def render_horse_chips(nums: list[int], df_horses: pd.DataFrame, is_axis: bool = False, sort_num: bool = True) -> str:
        num_to_name = dict(zip(df_horses["horse_num"].astype(int), df_horses["horse_name"]))
        cls = "horse-chip horse-chip-axis" if is_axis else "horse-chip"
        ordered_nums = sorted(int(n) for n in nums) if sort_num else [int(n) for n in nums]
        chips = []
        for n in ordered_nums:
            nm_esc = html.escape(str(num_to_name.get(n, "")))
            chips.append(f'<span class="{cls}">{n:02d} {nm_esc}</span>')
        return "".join(chips)

    # ==========================================================================
    # 買い目モード選択パネル（200円 / 300円 / 500円 / 2000円）
    # ==========================================================================
    st.markdown("### 買い目モード選択")

    if "selected_budget_mode" not in st.session_state:
        st.session_state["selected_budget_mode"] = "500"

    current_mode = st.session_state["selected_budget_mode"]

    def _set_budget_mode_cb(m_str: str):
        st.session_state["selected_budget_mode"] = m_str

    st.markdown('<div class="mode-btn-zone"></div>', unsafe_allow_html=True)
    btn_col0, btn_col1, btn_col2, btn_col3 = st.columns(4)
    with btn_col0:
        st.button(
            "200円",
            key="btn_mode_200",
            type="primary" if current_mode == "200" else "secondary",
            width="stretch",
            on_click=_set_budget_mode_cb,
            args=("200",),
        )
    with btn_col1:
        st.button(
            "300円",
            key="btn_mode_300",
            type="primary" if current_mode == "300" else "secondary",
            width="stretch",
            on_click=_set_budget_mode_cb,
            args=("300",),
        )
    with btn_col2:
        st.button(
            "500円",
            key="btn_mode_500",
            type="primary" if current_mode == "500" else "secondary",
            width="stretch",
            on_click=_set_budget_mode_cb,
            args=("500",),
        )
    with btn_col3:
        st.button(
            "2000円",
            key="btn_mode_2000",
            type="primary" if current_mode == "2000" else "secondary",
            width="stretch",
            on_click=_set_budget_mode_cb,
            args=("2000",),
        )

    current_mode = st.session_state["selected_budget_mode"]

    if current_mode == "200":
        m200 = budget_modes["mode_200"]
        df_200 = m200["tickets_df"]
        card_200 = (
            '<div class="bet-card">'
            f'<div class="bet-card-title">200円モード：期待値(EV)と的中率バランス超厳選2点（計 {len(df_200)}点 × 100円 ＝ {m200["total_cost"]}円）</div>'
            f'<div style="font-size:0.86rem; color:#475569;">現在の狙い方スタイル（{style_esc}）に基づき、全券種から最優先の2点だけを厳選抽出しています。</div>'
            '</div>'
        )
        st.markdown(card_200, unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("合計購入金額", f"{m200['total_cost']} 円（{len(df_200)}点）")
        c2.metric("平均期待値(EV)", f"{df_200['期待値(EV)'].mean():.2f}" if not df_200.empty else "-")
        c3.metric("最大想定払戻", f"{df_200['想定払戻(円)'].max():,} 円" if not df_200.empty else "-")
        st.dataframe(
            df_200[["券種", "組み合わせ", "対象馬名", "オッズ", "的中率(%)", "期待値(EV)", "購入額(円)", "想定払戻(円)"]]
            .style.format({"オッズ": "{:.1f}", "的中率(%)": "{:.2f}%", "期待値(EV)": "{:.2f}"}),
            width="stretch",
            hide_index=True,
        )

    elif current_mode == "500":
        m500 = budget_modes["mode_500"]
        df_500 = m500["tickets_df"]
        c1_html = render_horse_chips(m500.get("col1", m500["axis"]), race_df, is_axis=True, sort_num=True)
        c2_html = render_horse_chips(m500.get("col2", []), race_df, is_axis=False, sort_num=True)
        c3_html = render_horse_chips(m500.get("col3", m500["followers"]), race_df, is_axis=False, sort_num=True)
        card_500 = (
            '<div class="bet-card">'
            f'<div class="bet-card-title">500円モード：3連複 フォーメーション 1−2−4（計 {len(df_500)}点 × 100円 ＝ {m500["total_cost"]}円）</div>'
            f'<div style="margin-bottom:5px;"><strong>1列目（◎）：</strong> {c1_html}</div>'
            f'<div style="margin-bottom:5px;"><strong>2列目（○▲）：</strong> {c2_html}</div>'
            f'<div><strong>3列目（○▲△☆）：</strong> {c3_html}</div>'
            '</div>'
        )
        st.markdown(card_500, unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("合計購入金額", f"{m500['total_cost']} 円（{len(df_500)}点）")
        c2.metric("合成的中率", f"{df_500['三連複的中率(%)'].sum():.2f}%")
        c3.metric("想定払戻レンジ", f"{df_500['想定払戻(円)'].min():,} 〜 {df_500['想定払戻(円)'].max():,} 円")
        st.dataframe(
            df_500[["券種", "組み合わせ", "馬名トリオ", "三連複オッズ", "三連複的中率(%)", "三連複期待値(EV)", "購入額(円)", "想定払戻(円)"]]
            .style.format({"三連複オッズ": "{:.1f}", "三連複的中率(%)": "{:.2f}%", "三連複期待値(EV)": "{:.2f}"}),
            width="stretch",
            hide_index=True,
        )

    elif current_mode == "300":
        m300 = budget_modes["mode_300"]
        df_300 = m300["tickets_df"]
        card_300 = (
            '<div class="bet-card">'
            f'<div class="bet-card-title">300円モード：期待値(EV)と的中率バランス厳選3点（計 {len(df_300)}点 × 100円 ＝ {m300["total_cost"]}円）</div>'
            f'<div style="font-size:0.86rem; color:#475569;">現在の狙い方スタイル（{style_esc}）に基づき、全券種から現実的かつ妙味のある3点を抽出しています。</div>'
            '</div>'
        )
        st.markdown(card_300, unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("合計購入金額", f"{m300['total_cost']} 円（{len(df_300)}点）")
        c2.metric("平均期待値(EV)", f"{df_300['期待値(EV)'].mean():.2f}")
        c3.metric("最大想定払戻", f"{df_300['想定払戻(円)'].max():,} 円")
        st.dataframe(
            df_300[["券種", "組み合わせ", "対象馬名", "オッズ", "的中率(%)", "期待値(EV)", "購入額(円)", "想定払戻(円)"]]
            .style.format({"オッズ": "{:.1f}", "的中率(%)": "{:.2f}%", "期待値(EV)": "{:.2f}"}),
            width="stretch",
            hide_index=True,
        )

    else:
        m2000 = budget_modes["mode_2000"]
        df_trio_2000 = m2000["trio_df"]
        df_exacta_2000 = m2000["exacta_df"]
        df_wide_2000 = m2000["wide_df"]
        t_c1_html = render_horse_chips(m2000.get("trio_col1", m2000["trio_axis"]), race_df, is_axis=True, sort_num=True)
        t_c2_html = render_horse_chips(m2000.get("trio_col2", []), race_df, is_axis=False, sort_num=True)
        t_c3_html = render_horse_chips(m2000.get("trio_col3", m2000["trio_followers"]), race_df, is_axis=False, sort_num=True)
        ex_bx_html = render_horse_chips(m2000["exacta_box"], race_df, is_axis=False, sort_num=True)
        wd_bx_html = render_horse_chips(m2000["wide_box"], race_df, is_axis=False, sort_num=True)
        card_2000 = (
            '<div class="bet-card">'
            f'<div class="bet-card-title">2000円モード：3券種フルパッケージ（計 20点 × 100円 ＝ {m2000["total_cost"]:,}円）</div>'
            f'<div style="margin-bottom:5px;"><strong>1. 3連複 フォーメーション 1−2−4（500円）：</strong> {t_c1_html} − {t_c2_html} − {t_c3_html}</div>'
            f'<div style="margin-bottom:5px;"><strong>2. 馬単 4頭ボックス（1200円）：</strong> {ex_bx_html}</div>'
            f'<div><strong>3. ワイド 3頭ボックス（300円）：</strong> {wd_bx_html}</div>'
            '</div>'
        )
        st.markdown(card_2000, unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("合計投資額", f"{m2000['total_cost']:,} 円（20点）")
        c2.metric("3連複 5点合成的中率", f"{df_trio_2000['三連複的中率(%)'].sum():.2f}%")
        c3.metric("馬単 12点合成的中率", f"{df_exacta_2000['馬単的中率(%)'].sum():.2f}%")
        c4.metric("ワイド 3点延べ的中率", f"{df_wide_2000['ワイド的中率(%)'].sum():.2f}%")

        col_left, col_right = st.columns(2)
        with col_left:
            st.markdown("#### 1. 3連複 フォーメーション 1−2−4（5点・500円）")
            st.dataframe(
                df_trio_2000[["組み合わせ", "馬名トリオ", "三連複オッズ", "三連複的中率(%)", "三連複期待値(EV)", "想定払戻(円)"]]
                .style.format({"三連複オッズ": "{:.1f}", "三連複的中率(%)": "{:.2f}%", "三連複期待値(EV)": "{:.2f}"}),
                width="stretch",
                hide_index=True,
            )
            st.markdown("#### 3. ワイド 3頭ボックス（3点・300円）")
            st.dataframe(
                df_wide_2000[["組み合わせ", "馬名ペア", "ワイドオッズ", "ワイド的中率(%)", "ワイド期待値(EV)", "想定払戻(円)"]]
                .style.format({"ワイドオッズ": "{:.1f}", "ワイド的中率(%)": "{:.2f}%", "ワイド期待値(EV)": "{:.2f}"}),
                width="stretch",
                hide_index=True,
            )
        with col_right:
            st.markdown("#### 2. 馬単 4頭ボックス（12点・1200円）")
            st.dataframe(
                df_exacta_2000[["組み合わせ", "馬名順列", "馬単オッズ", "馬単的中率(%)", "馬単期待値(EV)", "想定払戻(円)"]]
                .style.format({"馬単オッズ": "{:.1f}", "馬単的中率(%)": "{:.2f}%", "馬単期待値(EV)": "{:.2f}"}),
                width="stretch",
                hide_index=True,
            )

    # ==========================================================================
    # 買い目保存 ＆ 即PAT連携アクションバー
    # ==========================================================================
    if current_mode == "200":
        proxy_modes = dict(budget_modes)
        proxy_modes["mode_300"] = budget_modes["mode_200"]
        active_ticket_rows = bet_tracker.extract_mode_ticket_rows("300", proxy_modes)
        for row_item in active_ticket_rows:
            if isinstance(row_item, dict) and "mode" in row_item:
                row_item["mode"] = "200円"
        ipat_data = bet_tracker.build_ipat_exports(race_meta, "300", proxy_modes, active_ticket_rows)
        ipat_data = {
            "human_text": str(ipat_data.get("human_text", "")).replace("300円", "200円"),
            "ipat_csv": str(ipat_data.get("ipat_csv", "")),
            "filename": str(ipat_data.get("filename", "ipat_200.csv")).replace("300", "200"),
        }
    else:
        active_ticket_rows = bet_tracker.extract_mode_ticket_rows(current_mode, budget_modes)
        ipat_data = bet_tracker.build_ipat_exports(race_meta, current_mode, budget_modes, active_ticket_rows)

    act_c1, act_c2, act_c3 = st.columns(3)
    with act_c1:
        if st.button(f"この{current_mode}円モード買い目を履歴に保存", type="primary", width="stretch"):
            saved_n, skipped_n = bet_tracker.append_bets_to_history(race_meta, active_ticket_rows)
            if saved_n > 0:
                st.success(f"{saved_n}点の買い目を保存しました。「戦績・回収率」タブから結果照合できます。")
            else:
                st.info(f"このレースの{current_mode}円モード買い目はすでに保存済みです（重複スキップ: {skipped_n}点）。")
    with act_c2:
        st.download_button(
            label="IPAT連携用CSVをダウンロード",
            data=ipat_data["ipat_csv"].encode("utf-8-sig"),
            file_name=ipat_data["filename"],
            mime="text/csv",
            width="stretch",
        )
    with act_c3:
        st.link_button(
            label="JRA 即PAT を開く",
            url="https://www.ipat.jra.go.jp/",
            width="stretch",
        )

    with st.expander("即PAT入力用テキスト・IPAT連携データを確認（右上のアイコンでコピー可能）"):
        st.caption("即PAT画面に入力しやすいまとめ表記です。右上のコピーボタンからメモやスマホへ貼り付けできます。")
        st.code(ipat_data["human_text"], language="text")
        st.caption("ipatgo 等のIPAT連動ツール向けCSVフォーマット:")
        st.code(ipat_data["ipat_csv"].strip(), language="text")

    # ==========================================================================
    # 出走表 ＋ 右側インライン詳細パネル（@st.fragment によりリロードなしで部分更新）
    # ==========================================================================
    @st.fragment
    def render_shutuba_and_detail_fragment(
        df_view: pd.DataFrame,
        rid_str: str,
        date_val_str: str,
        ev_th_val: float,
        ex_fav1_val: bool,
    ):
        valid_horse_nums = set(df_view["horse_num"].astype(int).tolist())
        sel_detail_h = st.session_state.get("selected_detail_horse")
        if sel_detail_h is not None and int(sel_detail_h) not in valid_horse_nums:
            sel_detail_h = None
            st.session_state["selected_detail_horse"] = None

        hdr_c1, hdr_c2 = st.columns([2.2, 1.4])
        with hdr_c1:
            st.markdown(
                f"### 出走表 <span style='font-size:0.86rem; color:#64748b; font-weight:600;'>{len(df_view)}頭（馬名クリックでリロードなしに右側に詳細・コース相性を表示）</span>",
                unsafe_allow_html=True,
            )
        with hdr_c2:
            quick_opts = ["馬詳細パネルを開く（AI順位順）"] + [
                f"AI{int(r['ai_rank'])}位 | {int(r['horse_num']):02d} {r['horse_name']}"
                for _, r in df_view.iterrows()
            ]
            quick_idx = 0
            if sel_detail_h is not None:
                for q_i, (_, r_q) in enumerate(df_view.iterrows(), start=1):
                    if int(r_q["horse_num"]) == int(sel_detail_h):
                        quick_idx = q_i
                        break

            quick_key = f"quick_horse_sel_{rid_str}"
            expected_q = quick_opts[quick_idx]
            if st.session_state.get(quick_key) != expected_q:
                st.session_state[quick_key] = expected_q

            def _on_quick_horse_change(q_key: str, default_opt: str):
                val = st.session_state.get(q_key, default_opt)
                if val == default_opt:
                    st.session_state["selected_detail_horse"] = None
                else:
                    st.session_state["selected_detail_horse"] = int(val.split("|")[1].strip().split()[0])

            st.selectbox(
                "馬詳細クイック切替",
                quick_opts,
                key=quick_key,
                label_visibility="collapsed",
                on_change=_on_quick_horse_change,
                args=(quick_key, quick_opts[0]),
            )

        # オフスクリーン配置の隠しトリガーボタン群（CSS＋JS両方で完全に非表示）
        st.markdown('<span class="hidden-horse-anchor"></span>', unsafe_allow_html=True)
        trig_cols = st.columns(max(1, len(df_view)))
        for idx_t, (_, r_t) in enumerate(df_view.iterrows()):
            u_t = int(r_t["horse_num"])
            with trig_cols[idx_t]:
                if st.button(f"PICK_H_{u_t}", key=f"frag_pick_h_{rid_str}_{u_t}"):
                    st.session_state["selected_detail_horse"] = u_t
                    sel_detail_h = u_t

        has_result = ("actual_rank" in df_view.columns) and df_view["actual_rank"].notna().any()
        rank_th = "<th>着順</th>" if has_result else ""

        table_rows_html = []
        for _, r in df_view.iterrows():
            ai_rank = int(r["ai_rank"])
            waku = int(np.clip(r["frame_num"], 1, 8))
            umaban = int(r["horse_num"])
            is_sel_row = (sel_detail_h is not None and int(sel_detail_h) == umaban)

            rank_td = ""
            row_bg_style = ""
            if has_result:
                ar = r.get("actual_rank", np.nan)
                if pd.notna(ar):
                    ar_i = int(ar)
                    if ar_i == 1:
                        rank_td = '<td style="text-align:center; font-size:1.15rem;">🥇</td>'
                        row_bg_style = ' style="background-color:#ffeef0;"'
                    elif ar_i == 2:
                        rank_td = '<td style="text-align:center; font-size:1.15rem;">🥈</td>'
                        row_bg_style = ' style="background-color:#fff5e6;"'
                    elif ar_i == 3:
                        rank_td = '<td style="text-align:center; font-size:1.15rem;">🥉</td>'
                        row_bg_style = ' style="background-color:#e8f7ff;"'
                    else:
                        rank_td = f'<td style="text-align:center; color:#64748b; font-weight:700;">{ar_i}着</td>'
                else:
                    rank_td = '<td style="text-align:center; color:#94a3b8;">-</td>'
                base_row_cls = ""
            else:
                base_row_cls = "row-rank-1" if ai_rank == 1 else ("row-rank-2" if ai_rank == 2 else ("row-rank-3" if ai_rank == 3 else ""))

            row_cls = f"{base_row_cls} row-selected".strip() if is_sel_row else base_row_cls

            ability = float(r["ability_score"])
            bar_pct = int(np.clip((ability - 35.0) / (75.0 - 35.0) * 100.0, 8, 100))
            if ability >= 56.0:
                bar_color = "#dc2626"
            elif ability >= 50.0:
                bar_color = "#f97316"
            else:
                bar_color = "#2563eb"

            prob_cls = "prob-hot" if ai_rank == 1 else ("prob-warm" if ai_rank == 2 else "prob-norm")
            ev_val = float(r["単勝期待値(EV)"])
            ev_style = "color:#dc2626; font-weight:800;" if ev_val >= ev_th_val else "color:#475569; font-weight:600;"

            mark_esc = html.escape(str(r["印"]))
            hname_esc = html.escape(str(r["horse_name"]))
            jock_esc = html.escape(str(r["jockey_id"]))

            row_str = (
                f'<tr class="{row_cls}"{row_bg_style}>'
                f'{rank_td}'
                f'<td><div class="pop-tag">{int(r["popularity"])}人気</div><div class="odds-val">{float(r["win_odds"]):.1f}</div></td>'
                f'<td style="font-weight:800;">{ai_rank}</td>'
                f'<td><span class="waku-badge waku-{waku}">{umaban}</span></td>'
                f'<td><span class="mark-badge">{mark_esc}</span></td>'
                f'<td class="horse-cell">'
                f'<div class="horse-title"><a class="horse-link" href="javascript:void(0);" data-horse="{umaban}">{hname_esc}</a></div>'
                f'<div class="jockey-sub">{jock_esc} &nbsp; {float(r["weight_carried"]):.1f}</div></td>'
                f'<td>{r["signal_html"]}</td>'
                f'<td>{r["conf_html"]}</td>'
                f'<td><div class="ability-wrap"><span class="ability-num">{ability:.1f}</span>'
                f'<div class="bar-bg"><div class="bar-fill" style="width:{bar_pct}%; background:{bar_color};"></div></div></div></td>'
                f'<td class="{prob_cls}">{float(r["pred_win_pct"]):.1f}%</td>'
                f'<td class="{prob_cls}">{float(r["pred_quinella_pct"]):.1f}%</td>'
                f'<td class="{prob_cls}">{float(r["pred_place_pct"]):.1f}%</td>'
                f'<td style="{ev_style}">{ev_val:.2f}</td>'
                f'</tr>'
            )
            table_rows_html.append(row_str)

        tbody_str = "".join(table_rows_html)
        shutuba_html = (
            '<div class="shutuba-wrapper"><table class="shutuba-table">'
            '<thead><tr>'
            f'{rank_th}'
            '<th>単勝オッズ ▼</th><th>AI順位 ▼</th><th>馬番</th><th>印</th>'
            '<th style="text-align:left; padding-left:10px;">馬名 / 騎手 ▼</th>'
            '<th>シグナル</th><th>信頼度</th><th>能力値 ▼</th>'
            '<th>勝率 ▼</th><th>2着内率 ▼</th><th>3着内率 ▼</th><th>単勝EV ▼</th>'
            '</tr></thead>'
            f'<tbody>{tbody_str}</tbody>'
            '</table></div>'
        )

        if sel_detail_h is not None:
            col_tbl, col_panel = st.columns([1.62, 1.0], gap="medium")
            with col_tbl:
                st.markdown(shutuba_html, unsafe_allow_html=True)
            with col_panel:
                horse_detail_view.render_horse_side_panel(
                    race_df=df_view,
                    selected_horse_num=int(sel_detail_h),
                    race_id=rid_str,
                    date_str=date_val_str,
                    ev_threshold=ev_th_val,
                    exclude_fav1=ex_fav1_val,
                    model=model,
                    feature_cols=feature_cols,
                    category_maps=category_maps,
                    train_model=train_model,
                )
        else:
            st.markdown(shutuba_html, unsafe_allow_html=True)

        # 隠しボタン行を確実に非表示化しつつ、馬名クリックをリロードなしで転送するJSブリッジ
        components.html(
            """
            <script>
            (function() {
                try {
                    const doc = window.parent.document;
                    const hidePickRow = () => {
                        const btns = doc.querySelectorAll('button');
                        for (const b of btns) {
                            const txt = (b.textContent || '').replace(/\\s+/g, '');
                            if (txt.startsWith('PICK_H_')) {
                                const row = b.closest('div[data-testid="stHorizontalBlock"]');
                                if (row) {
                                    row.style.position = 'fixed';
                                    row.style.left = '-9999px';
                                    row.style.top = '-9999px';
                                    row.style.height = '0px';
                                    row.style.overflow = 'hidden';
                                    row.style.opacity = '0';
                                }
                            }
                        }
                    };
                    hidePickRow();
                    setTimeout(hidePickRow, 150);

                    if (!doc.__umagorithmHorseClickBoundV2) {
                        doc.__umagorithmHorseClickBoundV2 = true;
                        doc.addEventListener('click', function(e) {
                            const link = e.target.closest('a.horse-link[data-horse]');
                            if (!link) return;
                            e.preventDefault();
                            e.stopPropagation();
                            const hNum = link.getAttribute('data-horse');
                            const targetLabel = 'PICK_H_' + hNum;
                            const buttons = doc.querySelectorAll('button');
                            for (const btn of buttons) {
                                const txt = (btn.textContent || '').replace(/\\s+/g, '');
                                if (txt === targetLabel) {
                                    btn.click();
                                    break;
                                }
                            }
                        }, true);
                    }
                } catch (err) {}
            })();
            </script>
            """,
            height=0,
        )

    render_shutuba_and_detail_fragment(
        df_view=race_df,
        rid_str=race_id_str,
        date_val_str=str(r_info["date"]),
        ev_th_val=ev_threshold,
        ex_fav1_val=exclude_fav1,
    )

    # ==========================================================================
    # レースの見どころ（約100文字・AI自動生成）
    # ==========================================================================
    highlight_txt = build_race_highlight_text(
        df_sorted=race_df,
        surface_short=surface_short,
        dist_i=dist_i,
        ev_th=ev_threshold,
    )
    highlight_html = (
        '<div class="highlight-card">'
        '<div class="highlight-title">AI レースの見どころ</div>'
        f'<p class="highlight-body">{html.escape(highlight_txt)}</p>'
        '</div>'
    )
    st.markdown(highlight_html, unsafe_allow_html=True)

# ==============================================================================
# タブ2：WIN5 期待値予想ツール
# ==============================================================================
elif active_tab == "WIN5 期待値予想":
    win5_engine.render_win5_tab(
        model=model,
        feature_cols=feature_cols,
        category_maps=category_maps,
        train_model=train_model,
        shutuba_scraper=shutuba_scraper,
        ai_weight=eff_ai_weight,
        selected_style_mode=selected_style_mode,
        exclude_fav1=exclude_fav1,
        style_short_badge=style_short_badge,
    )

# ==============================================================================
# タブ：レース一覧（カード形式）
# ==============================================================================
elif active_tab == "レース一覧":
    def _rl_fetch_day_cb():
        with st.spinner("直近のJRA開催レースを検索中..."):
            try:
                _cached_find_nearest_race_day.clear()
                found_d, races_found = _cached_find_nearest_race_day(target_date_str)
                st.session_state["fetched_race_list"] = races_found
                st.session_state["fetched_race_date"] = found_d
                st.session_state["last_sidebar_date"] = found_d
                if not races_found:
                    st.warning("直近のJRA開催レースが見つかりませんでした。左サイドバーから開催日を選択してください。")
                else:
                    venues_avail = list(dict.fromkeys(r["venue"] for r in races_found))
                    st.session_state["rl_selected_venue"] = venues_avail[0]
                    st.rerun()
            except Exception as e:
                st.error(f"一覧取得エラー: {e}")

    race_list_view.render_race_list_tab(
        fetched_list=st.session_state.get("fetched_race_list", []),
        date_str=st.session_state.get("fetched_race_date", target_date_str),
        artifact=artifact,
        train_model=train_model,
        shutuba_scraper=shutuba_scraper,
        base_ai_weight=ai_weight,
        auto_adjust_weight=auto_adjust_weight,
        get_effective_ai_weight_cb=get_effective_ai_weight,
        place_blend=float(np.clip(tuned_cfg.get("place_blend", 0.50), 0.0, 1.0)),
        selected_style_mode=selected_style_mode,
        exclude_fav1=exclude_fav1,
        max_axis_odds=float(tuned_cfg.get("max_axis_odds", 20.0)),
        ev_threshold=ev_threshold,
        train_status=train_status,
        on_select_race_cb=load_race_into_session,
        on_fetch_day_cb=_rl_fetch_day_cb,
        model_mtime=model_mtime,
        dampen_foreign_jockey=dampen_foreign_jockey,
    )

# ==============================================================================
# タブ2：本日の勝負レース（競馬新聞風）
# ==============================================================================
elif active_tab == "本日の勝負レース":
    pickup_races_view.render_pickup_races_tab(
        fetched_list=st.session_state.get("fetched_race_list", []),
        date_str=st.session_state.get("fetched_race_date", target_date_str),
        artifact=artifact,
        train_model=train_model,
        shutuba_scraper=shutuba_scraper,
        ai_weight=eff_ai_weight,
        place_blend=float(np.clip(tuned_cfg.get("place_blend", 0.50), 0.0, 1.0)),
        selected_style_mode=selected_style_mode,
        exclude_fav1=exclude_fav1,
        max_axis_odds=float(tuned_cfg.get("max_axis_odds", 20.0)),
        ev_threshold=ev_threshold,
        on_select_race_cb=lambda r_it, d_s, **kw: load_race_into_session(r_it, d_s, switch_to_main=True, **kw),
    )

# ==============================================================================
# タブ3：戦績・回収率ダッシュボード
# ==============================================================================
elif active_tab == "戦績・回収率":
    st.markdown("### 予想買い目の戦績・回収率管理")

    hist_df = bet_tracker.load_bet_history()

    top_a1, top_a2 = st.columns([2, 1])
    with top_a1:
        if st.button("未確定レースの結果をWebから自動照合して回収率を更新", type="primary", width="stretch"):
            with st.spinner("確定結果と公式払戻金を照合中..."):
                summary = bet_tracker.settle_pending_bets()
                if summary["settled_tickets"] > 0:
                    st.success(
                        f"照合完了: {summary['checked_races']}レース / {summary['settled_tickets']}点を判定しました（うち的中: {summary['hit_tickets']}点）。"
                    )
                    st.rerun()
                else:
                    st.info("新しく確定できた未照合レースはありませんでした（発走前、またはすべて照合済みです）。")
    with top_a2:
        if not hist_df.empty:
            st.download_button(
                label="戦績履歴CSVをダウンロード",
                data=hist_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="umagorithm_bet_history.csv",
                mime="text/csv",
                width="stretch",
            )

    if hist_df.empty:
        st.info(
            "保存されている買い目がまだありません。「レース予想・買い目」タブで200円 / 300円 / 500円 / 2000円モードを選び、「この買い目を履歴に保存」を押すとここに蓄積されます。"
        )
    else:
        settled_df = hist_df[hist_df["status"].isin(["的中", "不的中"])].copy()
        pending_count = int((hist_df["status"] == "未確定").sum())

        total_bet_settled = int(settled_df["amount"].sum()) if not settled_df.empty else 0
        total_payout = int(settled_df["payout"].sum()) if not settled_df.empty else 0
        net_profit = total_payout - total_bet_settled
        roi_pct = (total_payout / total_bet_settled * 100.0) if total_bet_settled > 0 else 0.0

        if not settled_df.empty:
            race_grp = settled_df.groupby(["race_id", "mode"]).agg(
                投資額=("amount", "sum"),
                払戻額=("payout", "sum"),
                的中点数=("status", lambda s: int((s == "的中").sum())),
            )
            race_hit_rate = (race_grp["的中点数"] > 0).mean() * 100.0
            hit_races = int((race_grp["的中点数"] > 0).sum())
            total_races = len(race_grp)
        else:
            race_hit_rate = 0.0
            hit_races = 0
            total_races = 0

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("確定済み総投資額", f"{total_bet_settled:,} 円", f"未確定: {pending_count}点")
        k2.metric("総払戻額", f"{total_payout:,} 円")
        k3.metric("トータル収支", f"{net_profit:+,} 円")
        k4.metric("総合回収率", f"{roi_pct:.1f}%")
        k5.metric("レース的中率", f"{race_hit_rate:.1f}%", f"{hit_races} / {total_races} 戦")

        if not settled_df.empty:
            def summarize_by_col(df_in: pd.DataFrame, group_col: str, label_name: str) -> pd.DataFrame:
                g = df_in.groupby(group_col, as_index=False).agg(
                    購入点数=("amount", "count"),
                    的中数=("status", lambda s: int((s == "的中").sum())),
                    投資額=("amount", "sum"),
                    払戻額=("payout", "sum"),
                )
                g["収支"] = g["払戻額"] - g["投資額"]
                g["的中率(%)"] = (g["的中数"] / g["購入点数"]) * 100.0
                g["回収率(%)"] = (g["払戻額"] / g["投資額"]) * 100.0
                return g.rename(columns={group_col: label_name})

            col_s1, col_s2 = st.columns(2)
            with col_s1:
                st.markdown("#### モード別 回収率（200円 / 300円 / 500円 / 2000円）")
                mode_summary = summarize_by_col(settled_df, "mode", "モード")
                st.dataframe(
                    mode_summary.style.format({
                        "投資額": "{:,}",
                        "払戻額": "{:,}",
                        "収支": "{:+,}",
                        "的中率(%)": "{:.1f}%",
                        "回収率(%)": "{:.1f}%",
                    }),
                    width="stretch",
                    hide_index=True,
                )

            with col_s2:
                st.markdown("#### 券種別 回収率")
                type_summary = summarize_by_col(settled_df, "ticket_type", "券種")
                st.dataframe(
                    type_summary.style.format({
                        "投資額": "{:,}",
                        "払戻額": "{:,}",
                        "収支": "{:+,}",
                        "的中率(%)": "{:.1f}%",
                        "回収率(%)": "{:.1f}%",
                    }),
                    width="stretch",
                    hide_index=True,
                )

        st.markdown("#### レース別 戦績一覧")
        race_summary = (
            hist_df.groupby(["date", "venue", "race_num", "race_title", "race_id", "mode"], as_index=False)
            .agg(
                点数=("amount", "count"),
                投資額=("amount", "sum"),
                払戻額=("payout", "sum"),
                状態=("status", lambda s: "未確定" if (s == "未確定").any() else ("的中" if (s == "的中").any() else "不的中")),
                確定結果=("actual_result", "first"),
            )
            .sort_values(["date", "race_id"], ascending=[False, False])
        )
        race_summary["収支"] = race_summary.apply(
            lambda r: 0 if r["状態"] == "未確定" else int(r["払戻額"] - r["投資額"]),
            axis=1,
        )
        race_summary["回収率(%)"] = race_summary.apply(
            lambda r: 0.0 if r["状態"] == "未確定" or r["投資額"] == 0 else (r["払戻額"] / r["投資額"]) * 100.0,
            axis=1,
        )
        st.dataframe(
            race_summary[["date", "venue", "race_num", "race_title", "mode", "点数", "投資額", "払戻額", "収支", "回収率(%)", "状態", "確定結果"]]
            .rename(columns={"date": "開催日", "venue": "場", "race_num": "R", "race_title": "レース名", "mode": "モード"})
            .style.format({"投資額": "{:,}", "払戻額": "{:,}", "収支": "{:+,}", "回収率(%)": "{:.1f}%"}),
            width="stretch",
            hide_index=True,
        )

        st.markdown("#### 買い目明細ログ")
        f_col1, f_col2 = st.columns(2)
        with f_col1:
            filter_status = st.multiselect("ステータスで絞り込み", ["未確定", "的中", "不的中"], default=["未確定", "的中", "不的中"])
        with f_col2:
            filter_mode = st.multiselect("モードで絞り込み", ["200円", "300円", "500円", "2000円"], default=["200円", "300円", "500円", "2000円"])

        view_df = hist_df[hist_df["status"].isin(filter_status) & hist_df["mode"].isin(filter_mode)].copy()
        view_df["combination"] = view_df["combination"].str.replace(">", "→", regex=False)
        st.dataframe(
            view_df[["date", "venue", "race_num", "mode", "ticket_type", "combination", "horse_names", "amount", "pred_odds", "status", "payout", "actual_result"]]
            .rename(columns={
                "date": "開催日",
                "venue": "場",
                "race_num": "R",
                "mode": "モード",
                "ticket_type": "券種",
                "combination": "組み合わせ",
                "horse_names": "対象馬名",
                "amount": "投資(円)",
                "pred_odds": "予想時オッズ",
                "status": "判定",
                "payout": "払戻(円)",
                "actual_result": "確定上位",
            })
            .style.format({"予想時オッズ": "{:.1f}", "投資(円)": "{:,}", "払戻(円)": "{:,}"}),
            width="stretch",
            hide_index=True,
        )

        with st.expander("履歴の削除・リセット"):
            del_options = [
                f"{r['date']} {r['venue']}{r['race_num']}R ({r['mode']}) | {r['race_id']}"
                for _, r in race_summary.iterrows()
            ]
            if del_options:
                sel_del = st.selectbox("削除するレース履歴を選択", del_options)
                if st.button("選択したレースの履歴を削除"):
                    target_rid = sel_del.split("|")[-1].strip()
                    target_mode = sel_del.split("(")[-1].split(")")[0].strip()
                    bet_tracker.delete_race_from_history(target_rid, target_mode)
                    st.success("削除しました。")
                    st.rerun()

            st.divider()
            confirm_clear = st.checkbox("すべての戦績履歴を完全に削除する（元に戻せません）")
            if st.button("全履歴をリセット", disabled=not confirm_clear):
                bet_tracker.clear_all_history()
                st.success("全履歴をリセットしました。")
                st.rerun()

# ==============================================================================
# タブ4：ヘルプ・算出ロジック解説画面
# ==============================================================================
elif active_tab == "ヘルプ・算出ロジック解説":
    t_badge_esc = html.escape(train_status["badge"])
    t_detail_esc = html.escape(train_status["detail"])
    help_html_1 = (
        '<div class="help-card">'
        '<h4>1. ウマゴリズム モデルと学習データの状態</h4>'
        f'<p style="margin-bottom:8px;"><strong>ステータス：</strong> {t_badge_esc}</p>'
        f'<p style="color:#475569; margin-bottom:0;">{t_detail_esc}</p>'
        '</div>'
        '<div class="help-card">'
        '<h4>2. 馬詳細サイドパネル＆ボタン操作の使い方</h4>'
        '<table class="help-table">'
        '<thead><tr><th>機能・ボタン</th><th>動作内容</th></tr></thead>'
        '<tbody>'
        '<tr><td><strong>出走表の馬名クリック</strong></td><td>ページ全体を再読み込み（リロード）せず、出走表の右側に馬詳細パネルだけを部分表示します。スクロール位置を保ったまま「‹ 前の馬 / 次の馬 ›」で全頭を素早く確認できます。</td></tr>'
        '<tr><td><strong>開催馬場ボタン（東京・京都 等）</strong></td><td>開催日のレース一覧を取得すると、当日の開催場が丸角ボタンで並びます。タップするだけで別会場の同R（またはメインR）へ即座に切り替わります。</td></tr>'
        '<tr><td><strong>← 前R / 1R〜12R / 次R →</strong></td><td>選択中の競馬場の前後のレースや指定R番号へワンタップで移動し、出馬表と全オッズを自動取得します。</td></tr>'
        '<tr><td><strong>最新更新</strong></td><td>発走直前のオッズ変動を取り込むため、現在表示しているレースのオッズを再取得します。</td></tr>'
        '</tbody>'
        '</table>'
        '</div>'
        '<div class="help-card">'
        '<h4>3. 狙い方スタイル・AI独自度・軸安全装置の仕組み</h4>'
        '<table class="help-table">'
        '<thead><tr><th>設定項目</th><th>内容と効果</th></tr></thead>'
        '<tbody>'
        '<tr><td><strong>標準バランス（初期設定）</strong></td><td>3着内モデルと単勝モデルを組み合わせ、3着内率トップの安定軸から期待値の高い相手を絡める王道スタイルです。</td></tr>'
        '<tr><td><strong>堅実重視（的中率優先）</strong></td><td>軸・相手ともに3着内率上位馬に限定し、的中率を最優先します。</td></tr>'
        '<tr><td><strong>穴狙い特化（高配当EV優先）</strong></td><td>相手候補で期待値（EV）の大きさを優先して高配当を狙います。</td></tr>'
        '<tr><td><strong>AI独自度＆レース種別自動補正</strong></td><td>新馬戦・未勝利戦など過去走情報が少ないレースではAI独自度を自動で抑え（30%）、実オッズの評価を厚めに加味することで的中率のブレを防ぎます。</td></tr>'
        '</tbody>'
        '</table>'
        '</div>'
        '<div class="help-card">'
        '<h4>4. 出馬表「信頼度」「シグナル」の見方</h4>'
        '<p style="color:#475569; margin-bottom:10px;">出馬表の信頼度とシグナルは、AIが算出した<strong>3着内率（安定度）</strong>・<strong>勝率</strong>・<strong>単勝期待値（EV）</strong>を組み合わせて自動判定しています。</p>'
        '<table class="help-table">'
        '<thead><tr><th>信頼度</th><th>目安となる評価</th><th>買い目での活用イメージ</th></tr></thead>'
        '<tbody>'
        '<tr><td><strong>S</strong></td><td>3着内率・勝率ともに抜けており、AI評価の確信度が最も高い</td><td>1列目（◎）の最有力。軸として最も信頼しやすい</td></tr>'
        '<tr><td><strong>A</strong></td><td>安定感が高く、好走確率と期待値のバランスが優秀</td><td>軸候補または2列目（○・▲）の中心</td></tr>'
        '<tr><td><strong>B</strong></td><td>馬券圏内のチャンスがあり、オッズ妙味（EV）も狙える</td><td>2列目〜3列目（▲・△・☆）の相手・穴枠</td></tr>'
        '<tr><td><strong>-</strong></td><td>展開待ち・評価拮抗、または期待値が基準未満</td><td>基本は様子見（高EVの穴馬のみ3列目で検討）</td></tr>'
        '</tbody>'
        '</table>'
        '<table class="help-table" style="margin-top:10px;">'
        '<thead><tr><th>シグナル</th><th>意味</th></tr></thead>'
        '<tbody>'
        '<tr><td><strong>軸</strong></td><td>AI評価の最上位グループ（フォーメーション1列目の有力候補）</td></tr>'
        '<tr><td><strong>複勝圏</strong></td><td>3着内率が高く、馬券内に絡む可能性が高い馬</td></tr>'
        '<tr><td><strong>紐候補</strong></td><td>3着狙いや高配当の相手として押さえたい馬</td></tr>'
        '<tr><td><strong>様子見</strong></td><td>現時点のAI評価では優先度が低い馬</td></tr>'
        '</tbody>'
        '</table>'
        '</div>'
    )

    st.markdown(help_html_1, unsafe_allow_html=True)

# ページ遷移時に画面最上部へスムーズスクロールする
if st.session_state.pop("scroll_to_top", False):
    components.html(
        """
        <script>
        (function() {
            try {
                window.parent.scrollTo({ top: 0, behavior: 'smooth' });
                const main = window.parent.document.querySelector('section.main');
                if (main) main.scrollTo({ top: 0, behavior: 'smooth' });
            } catch (e) {}
        })();
        </script>
        """,
        height=0,
    )

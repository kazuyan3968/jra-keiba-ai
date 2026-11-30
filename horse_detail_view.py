from datetime import datetime
import html
import re
import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
import streamlit as st

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Referer": "https://race.netkeiba.com/",
}

VENUE_RE = re.compile(
    r"(札幌|函館|福島|新潟|東京|中山|中京|京都|阪神|小倉|大井|川崎|船橋|浦和|門別|盛岡|水沢|金沢|笠松|名古屋|園田|姫路|高知|佐賀|帯広|海外)"
)

FIXED_HURDLE_VENUES = {"中山", "阪神"}
MOVABLE_HURDLE_VENUES = {"東京", "京都", "中京", "新潟", "福島", "小倉"}

LEFT_TURN_VENUES = {"東京", "新潟", "中京"}
RIGHT_TURN_VENUES = {"中山", "阪神", "京都", "札幌", "函館", "福島", "小倉"}
LONG_STRAIGHT_VENUES = {"東京", "新潟", "中京", "阪神", "京都"}
COMPACT_VENUES = {"中山", "福島", "小倉", "札幌", "函館"}


def _safe_int(val, default: int = 0) -> int:
    if val is None or pd.isna(val):
        return default
    try:
        return int(float(val))
    except (ValueError, TypeError):
        return default


def _safe_float(val, default: float = 0.0) -> float:
    if val is None or pd.isna(val):
        return default
    try:
        return float(val)
    except (ValueError, TypeError):
        return default


def _hurdle_course_type(venue: str) -> str:
    v = str(venue or "").strip()
    if v in FIXED_HURDLE_VENUES:
        return "固定障害"
    if v in MOVABLE_HURDLE_VENUES:
        return "置き障害"
    return ""


def _turn_direction(venue: str) -> str:
    v = str(venue or "").strip()
    if v in LEFT_TURN_VENUES:
        return "左回り"
    if v in RIGHT_TURN_VENUES:
        return "右回り"
    return ""


def _straight_category(venue: str) -> str:
    v = str(venue or "").strip()
    if v in LONG_STRAIGHT_VENUES:
        return "大箱・直線長め"
    if v in COMPACT_VENUES:
        return "小回り・急コーナー"
    return ""


def _make_soup(html_txt: str) -> BeautifulSoup:
    try:
        return BeautifulSoup(html_txt, "lxml")
    except Exception:
        return BeautifulSoup(html_txt, "html.parser")


def _decode_html(resp: requests.Response) -> str:
    raw = resp.content
    head = raw[:3500].lower()
    m = re.search(rb"charset\s*=\s*['\"]?([a-z0-9_-]+)", head)
    if m:
        enc = m.group(1).decode("ascii", errors="ignore")
        if "euc" in enc:
            return raw.decode("euc_jp", errors="replace")
        if "shift" in enc or "sjis" in enc or "cp932" in enc:
            return raw.decode("cp932", errors="replace")
        if "utf" in enc:
            try:
                return raw.decode("utf-8", errors="strict")
            except UnicodeDecodeError:
                pass
    for enc in ("utf-8", "euc_jp", "cp932"):
        try:
            return raw.decode(enc, errors="strict")
        except UnicodeDecodeError:
            continue
    return raw.decode("euc_jp", errors="replace")


def _norm_name(s: str) -> str:
    return re.sub(r"\s+", "", str(s or "")).strip()


def _norm_jockey_key(s: str) -> str:
    """騎手名の表記揺れ（L トーレス / トーレス、Cルメール / ルメール、▲減量記号など）を吸収して比較用キーを返す"""
    t = re.sub(r"\s+", "", str(s or "")).strip()
    t = re.sub(r"^[▲△☆◇★]+", "", t)
    t = re.sub(r"^[A-Za-zＡ-Ｚ．.]+", "", t)
    return t


def _short_date(d_str: str, ref_year: str = "") -> str:
    s = str(d_str or "").strip().replace(".", "/")
    m = re.match(r"^(\d{4})/(\d{1,2})/(\d{1,2})$", s)
    if not m:
        return s or "-"
    y, mo, dy = m.group(1), int(m.group(2)), int(m.group(3))
    if ref_year and y == ref_year:
        return f"{mo:02d}/{dy:02d}"
    return f"{y[2:]}/{mo:02d}/{dy:02d}"


def _parse_date_obj(d_str: str):
    s = str(d_str or "").strip().replace(".", "/")
    m = re.match(r"^(\d{4})/(\d{1,2})/(\d{1,2})$", s)
    if not m:
        return None
    try:
        return datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None


def _clean_venue(v_str: str) -> str:
    s = str(v_str or "").strip()
    m = VENUE_RE.search(s)
    if m:
        return m.group(1)
    s2 = re.sub(r"\d+", "", s).strip()
    return s2[:4] if s2 else "-"


def _season_label(date_str: str) -> str:
    s = str(date_str or "").strip().replace(".", "/")
    m = re.match(r"^\d{4}/(\d{1,2})/\d{1,2}$", s)
    if not m:
        return ""
    mo = int(m.group(1))
    if mo in (3, 4, 5):
        return "春(3〜5月)"
    if mo in (6, 7, 8):
        return "夏(6〜8月)"
    if mo in (9, 10, 11):
        return "秋(9〜11月)"
    return "冬(12〜2月)"


def _fmt_rank_opt(val) -> str:
    if val is None or pd.isna(val):
        return "-"
    try:
        return f"{int(float(val))}着"
    except (ValueError, TypeError):
        return "-"


def _grade_num_to_label(val) -> str:
    if val is None or pd.isna(val):
        return "不明"
    try:
        v = float(val)
    except (ValueError, TypeError):
        return "不明"
    if v >= 4.8:
        return "G1"
    if v >= 3.8:
        return "G2"
    if v >= 2.8:
        return "G3"
    if v >= 1.8:
        return "OP/L"
    if v >= 1.4:
        return "3勝"
    if v >= 1.1:
        return "2勝"
    if v >= 0.8:
        return "1勝"
    return "新馬/未勝利"


@st.cache_data(ttl=600, show_spinner=False)
def _fetch_race_horse_meta(race_id: str) -> dict:
    """
    shutuba.html から全馬の horse_id・性齢（例: 牡4）・馬名マップを一括取得してキャッシュする。
    """
    meta_by_num: dict[int, dict] = {}
    url = f"https://race.netkeiba.com/race/shutuba.html?race_id={race_id}"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        if resp.status_code != 200:
            return meta_by_num
        soup = _make_soup(_decode_html(resp))
        for tr in soup.select("tr.HorseList"):
            tds = tr.find_all("td")
            num_el = tr.select_one("td[class*='Umaban']")
            if num_el is None and len(tds) > 1:
                num_el = tds[1]
            if not num_el:
                continue
            ntxt = re.sub(r"\D", "", num_el.get_text(strip=True))
            if not ntxt.isdigit():
                continue
            hnum = int(ntxt)

            h_id = ""
            h_name = ""
            a_el = tr.select_one("span.HorseName a") or tr.select_one("a[href*='/horse/']")
            if a_el:
                h_name = a_el.get_text(strip=True)
                hm = re.search(r"/horse/([a-zA-Z0-9]+)", a_el.get("href", ""))
                if hm:
                    h_id = hm.group(1)

            barei_el = tr.select_one("td.Barei")
            sex_age = barei_el.get_text(strip=True) if barei_el else ""
            if not sex_age:
                for td in tds:
                    tt = td.get_text(strip=True)
                    if re.match(r"^[牡牝セ]\d+$", tt):
                        sex_age = tt
                        break

            meta_by_num[hnum] = {
                "horse_id": h_id,
                "horse_name": h_name,
                "sex_age": sex_age,
            }
    except Exception:
        pass
    return meta_by_num


def _parse_db_results_table(soup: BeautifulSoup, max_runs: int = 50) -> list[dict]:
    """db.netkeiba.com の table.db_h_race_results から全過去走（最大max_runs走）を列名ベースで抽出する"""
    tbl = soup.select_one("table.db_h_race_results")
    if not tbl:
        return []

    header_row = tbl.find("tr")
    if not header_row:
        return []
    ths = [re.sub(r"\s+", "", th.get_text(strip=True)) for th in header_row.find_all(["th", "td"])]
    col_map = {name: i for i, name in enumerate(ths)}

    def _cell(tds, key_candidates: tuple[str, ...]) -> str:
        for k in key_candidates:
            if k in col_map and col_map[k] < len(tds):
                return re.sub(r"\s+", " ", tds[col_map[k]].get_text(" ", strip=True)).strip()
        return ""

    runs = []
    for tr in tbl.find_all("tr")[1:]:
        tds = tr.find_all("td")
        if len(tds) < 10:
            continue
        date_raw = _cell(tds, ("日付",))
        if not re.match(r"^\d{4}/\d{1,2}/\d{1,2}$", date_raw):
            continue

        rank_raw = _cell(tds, ("着順",))
        if not rank_raw:
            continue
        head_raw = re.sub(r"\D", "", _cell(tds, ("頭数",)))
        pop_raw = re.sub(r"\D", "", _cell(tds, ("人気",)))
        venue_raw = _clean_venue(_cell(tds, ("開催",)))
        race_name = _cell(tds, ("レース名",))
        jockey = _cell(tds, ("騎手",))
        kinryo = _cell(tds, ("斤量",))
        dist_raw = _cell(tds, ("距離",))
        cond_raw = _cell(tds, ("馬場",))
        time_raw = _cell(tds, ("タイム",))
        diff_raw = _cell(tds, ("着差",))
        pass_raw = _cell(tds, ("通過",))
        agari_raw = _cell(tds, ("上り", "上がり"))
        wt_raw = _cell(tds, ("馬体重",))
        rival_raw = _cell(tds, ("勝ち馬(2着馬)", "勝ち馬"))

        runs.append({
            "date_full": date_raw,
            "venue": venue_raw,
            "race_name": race_name or "-",
            "distance": dist_raw or "-",
            "condition": cond_raw or "-",
            "rank": rank_raw,
            "head": head_raw,
            "popularity": pop_raw,
            "time": time_raw or "-",
            "diff": diff_raw or "-",
            "passing": pass_raw or "-",
            "agari": agari_raw or "-",
            "jockey": jockey or "-",
            "kinryo": kinryo or "-",
            "weight": wt_raw or "-",
            "rival": rival_raw or "-",
        })
        if len(runs) >= max_runs:
            break
    return runs


def _parse_shutuba_past_for_horse(race_id: str, horse_num: int, horse_name: str) -> dict:
    """
    race.netkeiba.com/race/shutuba_past.html から対象馬の過去5走と基本情報を抽出するフォールバック。
    """
    out = {"horse_id": "", "sire": "", "bms": "", "sex_age": "", "runs": []}
    url = f"https://race.netkeiba.com/race/shutuba_past.html?race_id={race_id}"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        if resp.status_code != 200:
            return out
        soup = _make_soup(_decode_html(resp))
        target_tr = None
        norm_target = _norm_name(horse_name)

        rows = soup.select("tr.HorseList")
        if norm_target:
            for tr in rows:
                row_txt = _norm_name(tr.get_text(" ", strip=True))
                if norm_target in row_txt:
                    target_tr = tr
                    break

        if target_tr is None:
            for tr in rows:
                tds = tr.find_all("td")
                cand_els = [
                    tr.select_one("td[class*='Umaban']"),
                    tr.select_one("td[class*='Num']"),
                    tds[1] if len(tds) > 1 else None,
                ]
                for el in cand_els:
                    if el is None:
                        continue
                    nt = re.sub(r"\D", "", el.get_text(strip=True))
                    if nt.isdigit() and int(nt) == int(horse_num):
                        target_tr = tr
                        break
                if target_tr is not None:
                    break

        if target_tr is None:
            return out

        h_link = target_tr.select_one("a[href*='/horse/']")
        if h_link:
            hm = re.search(r"/horse/([a-zA-Z0-9]+)", h_link.get("href", ""))
            if hm:
                out["horse_id"] = hm.group(1)

        info_td = target_tr.select_one("td.Horse_Info") or target_tr
        info_txt = info_td.get_text(" ", strip=True)
        m_sa = re.search(r"([牡牝セ]\d+)", info_txt)
        if m_sa:
            out["sex_age"] = m_sa.group(1)

        h01 = target_tr.select_one("div.Horse01")
        if h01:
            out["sire"] = h01.get_text(" ", strip=True).strip()
        h03 = target_tr.select_one("div.Horse03")
        if h03:
            bms_txt = h03.get_text(" ", strip=True)
            m_bms = re.search(r"\(([^)]+)\)", bms_txt)
            if m_bms:
                out["bms"] = m_bms.group(1).strip()

        past_tds = target_tr.select("td[class*='Past']")
        runs = []
        for ptd in past_tds[:5]:
            full_txt = re.sub(r"\s+", " ", ptd.get_text(" ", strip=True))
            if not full_txt or full_txt in ("-", "--") or not re.search(r"\d{4}\.\d{2}\.\d{2}", full_txt):
                continue

            d01 = ptd.select_one("div.Data01")
            d02 = ptd.select_one("div.Data02")
            d03 = ptd.select_one("div.Data03")
            d05 = ptd.select_one("div.Data05")
            d06 = ptd.select_one("div.Data06")
            d07 = ptd.select_one("div.Data07")

            d01_txt = re.sub(r"\s+", " ", d01.get_text(" ", strip=True)) if d01 else full_txt
            m_date = re.search(r"(\d{4}\.\d{2}\.\d{2})", d01_txt)
            date_full = m_date.group(1).replace(".", "/") if m_date else ""

            rank_el = ptd.select_one("span.Num")
            rank_str = rank_el.get_text(strip=True) if rank_el else ""
            if not rank_str and d01:
                m_rk = re.search(r"\b(\d{1,2})\s*$", d01_txt)
                rank_str = m_rk.group(1) if m_rk else "-"

            venue_val = _clean_venue(d01_txt)
            race_name = re.sub(r"\s+", " ", d02.get_text(" ", strip=True)) if d02 else "-"

            d03_txt = re.sub(r"\s+", " ", d03.get_text(" ", strip=True)) if d03 else full_txt
            m_head = re.search(r"(\d{1,2})頭", d03_txt)
            head_val = m_head.group(1) if m_head else ""
            m_pop = re.search(r"(\d{1,2})人", d03_txt)
            pop_val = m_pop.group(1) if m_pop else ""

            j_clean = re.sub(r"\d+頭|\d+番|\d+人|\d{2}\.\d", "", d03_txt).strip()
            jockey_val = j_clean.split()[0] if j_clean else "-"

            d05_txt = re.sub(r"\s+", " ", d05.get_text(" ", strip=True)) if d05 else full_txt
            m_dist = re.search(r"([芝ダ障]\d{3,4})", d05_txt)
            dist_val = m_dist.group(1) if m_dist else "-"
            m_time = re.search(r"(\d:\d{2}\.\d|\d{2}\.\d)", d05_txt)
            time_val = m_time.group(1) if m_time else "-"
            m_cond = re.search(r"(良|稍重|稍|重|不良)", d05_txt)
            cond_val = m_cond.group(1) if m_cond else "-"

            d06_txt = re.sub(r"\s+", " ", d06.get_text(" ", strip=True)) if d06 else full_txt
            m_agari = re.search(r"\((\d{2}\.\d)\)", d06_txt)
            agari_val = m_agari.group(1) if m_agari else "-"
            m_wt = re.search(r"(\d{3}\([+-]?\d+\)|\d{3})", d06_txt)
            wt_val = m_wt.group(1) if m_wt else "-"
            m_pass = re.search(r"^([\d-]+)", d06_txt)
            pass_val = m_pass.group(1) if m_pass else "-"

            d07_txt = re.sub(r"\s+", " ", d07.get_text(" ", strip=True)) if d07 else ""
            m_diff = re.search(r"\(([+-]?\d+\.\d)\)", d07_txt)
            diff_val = m_diff.group(1) if m_diff else "-"

            runs.append({
                "date_full": date_full,
                "venue": venue_val,
                "race_name": race_name,
                "distance": dist_val,
                "condition": cond_val,
                "rank": rank_str or "-",
                "head": head_val,
                "popularity": pop_val,
                "time": time_val,
                "diff": diff_val,
                "passing": pass_val,
                "agari": agari_val,
                "jockey": jockey_val,
                "kinryo": "-",
                "weight": wt_val,
                "rival": "-",
            })

        out["runs"] = runs
    except Exception:
        pass
    return out


@st.cache_data(ttl=600, show_spinner=False)
def fetch_horse_profile_and_past5(race_id: str, horse_num: int, horse_name: str) -> dict:
    """
    4段フォールバックで個別馬の基本プロフィール（性齢・厩舎・血統・通算成績）と全戦績を取得する。
    """
    info = {
        "horse_id": "",
        "horse_url": "",
        "sex_age": "",
        "trainer": "",
        "sire": "",
        "bms": "",
        "career": "",
        "runs": [],
    }

    meta_map = _fetch_race_horse_meta(race_id)
    h_meta = meta_map.get(int(horse_num), {})
    if not h_meta and horse_name:
        norm_t = _norm_name(horse_name)
        for v in meta_map.values():
            if _norm_name(v.get("horse_name", "")) == norm_t:
                h_meta = v
                break

    horse_id = str(h_meta.get("horse_id", "") or "")
    info["sex_age"] = str(h_meta.get("sex_age", "") or "")

    past_fb = None
    if not horse_id:
        past_fb = _parse_shutuba_past_for_horse(race_id, horse_num, horse_name)
        horse_id = past_fb.get("horse_id", "")
        if not info["sex_age"]:
            info["sex_age"] = past_fb.get("sex_age", "")
        info["sire"] = past_fb.get("sire", "")
        info["bms"] = past_fb.get("bms", "")
        info["runs"] = past_fb.get("runs", [])

    if horse_id:
        info["horse_id"] = horse_id
        info["horse_url"] = f"https://db.netkeiba.com/horse/{horse_id}/"
        db_headers = {**HEADERS, "Referer": "https://db.netkeiba.com/"}

        try:
            resp = requests.get(info["horse_url"], headers=db_headers, timeout=12)
            if resp.status_code == 200:
                soup = _make_soup(_decode_html(resp))

                if not info["sex_age"]:
                    p01 = soup.select_one("div.horse_title p.txt_01") or soup.select_one("p.txt_01")
                    if p01:
                        m_sa = re.search(r"([牡牝セ]\d+)", p01.get_text(" ", strip=True))
                        if m_sa:
                            info["sex_age"] = m_sa.group(1)

                prof_tbl = soup.select_one("table.db_prof_table")
                if prof_tbl:
                    for tr in prof_tbl.find_all("tr"):
                        th = tr.find("th")
                        td = tr.find("td")
                        if not th or not td:
                            continue
                        k_txt = th.get_text(strip=True)
                        v_txt = re.sub(r"\s+", " ", td.get_text(" ", strip=True)).strip()
                        if "調教師" in k_txt and v_txt:
                            info["trainer"] = v_txt
                        elif "通算成績" in k_txt and v_txt:
                            info["career"] = v_txt

                blood_tbl = soup.select_one("table.blood_table")
                if blood_tbl:
                    b_trs = blood_tbl.find_all("tr")
                    if len(b_trs) >= 1:
                        td0 = b_trs[0].find("td")
                        if td0:
                            a0 = td0.find("a")
                            info["sire"] = a0.get_text(strip=True) if a0 else td0.get_text(" ", strip=True).split()[0]
                    if len(b_trs) >= 3:
                        tds2 = b_trs[2].find_all("td")
                        if len(tds2) >= 2:
                            a_bms = tds2[1].find("a")
                            info["bms"] = a_bms.get_text(strip=True) if a_bms else tds2[1].get_text(" ", strip=True).split()[0]

                db_runs = _parse_db_results_table(soup, max_runs=50)
                if db_runs:
                    info["runs"] = db_runs
        except Exception:
            pass

        if not info["runs"]:
            ajax_headers = {
                **db_headers,
                "Referer": info["horse_url"],
                "X-Requested-With": "XMLHttpRequest",
            }
            for sub_url in (
                f"https://db.netkeiba.com/horse/ajax_horse_results.html?id={horse_id}",
                f"https://db.netkeiba.com/horse/result/{horse_id}/",
            ):
                try:
                    resp_s = requests.get(sub_url, headers=ajax_headers, timeout=12)
                    if resp_s.status_code != 200:
                        continue
                    soup_s = _make_soup(_decode_html(resp_s))
                    sub_runs = _parse_db_results_table(soup_s, max_runs=50)
                    if sub_runs:
                        info["runs"] = sub_runs
                        break
                except Exception:
                    continue

    if not info["runs"] or not info["sire"]:
        if past_fb is None:
            past_fb = _parse_shutuba_past_for_horse(race_id, horse_num, horse_name)
        if not info["runs"] and past_fb.get("runs"):
            info["runs"] = past_fb["runs"]
        if not info["sire"] and past_fb.get("sire"):
            info["sire"] = past_fb["sire"]
        if not info["bms"] and past_fb.get("bms"):
            info["bms"] = past_fb["bms"]

    return info


def _summarize_hurdle_tendencies(
    all_runs: list[dict],
    target_venue: str,
    target_distance: int,
    target_date: str,
    target_cond: str,
    row: pd.Series,
) -> dict:
    """
    障害レース専用の特徴・適性サマリー生成：
    ・障害成績 vs 平地成績の分離
    ・初障害 / 障害2戦目（飛越慣れ）/ 経験馬の判定
    ・固定障害（中山・阪神） vs 置き障害（東京・京都・中京・新潟・福島・小倉）のコース系統ローテ
    ・今走馬場（道悪/良）・障害脚質
    """
    parsed = []
    for r in all_runs:
        rk_s = str(r.get("rank", "")).strip()
        dist_s = str(r.get("distance", "")).strip()
        r_name = str(r.get("race_name", "")).strip()
        is_h = dist_s.startswith("障") or ("障害" in r_name)
        is_fall = rk_s in ("中", "止", "除", "取")
        if not rk_s.isdigit() and not is_fall:
            continue
        parsed.append({
            "date": str(r.get("date_full", "")),
            "venue": str(r.get("venue", "")),
            "distance": dist_s,
            "condition": str(r.get("condition", "")),
            "rank": int(rk_s) if rk_s.isdigit() else 99,
            "is_fall": is_fall,
            "is_hurdle": is_h,
            "passing": str(r.get("passing", "")),
            "jockey": str(r.get("jockey", "")),
        })

    h_runs = [x for x in parsed if x["is_hurdle"]]
    f_runs = [x for x in parsed if not x["is_hurdle"]]

    fb_h_cnt = _safe_int(row.get("past_hurdle_runs5"), 0)
    total_h_cnt = max(len(h_runs), fb_h_cnt)

    cur_ctype = _hurdle_course_type(target_venue)

    def _stats(sub: list[dict]) -> tuple[int, int, int, int, float]:
        n = len(sub)
        w = sum(1 for x in sub if x["rank"] == 1)
        s = sum(1 for x in sub if x["rank"] == 2)
        t = sum(1 for x in sub if x["rank"] == 3)
        p_rate = (w + s + t) / n if n > 0 else 0.0
        return w, s, t, n - (w + s + t), p_rate

    bullets = []
    badges = []
    headline_parts = []

    if total_h_cnt == 0:
        badges.append(("初障害", "#b91c1c", "#fef2f2"))
        if cur_ctype:
            badges.append((f"{target_venue}({cur_ctype})", "#047857", "#ecfdf5"))
        headline_parts.append("今回が初障害の挑戦馬")
        if f_runs:
            fw, fs, ft, fo, _ = _stats(f_runs)
            bullets.append(
                f"初障害診断：今回が障害初戦（平地戦績 [{fw}-{fs}-{ft}-{fo}]）。"
                "平地の脚力だけでなく、1戦目からの飛越センスと障害騎手の起用が鍵になります。"
            )
        else:
            bullets.append("初障害診断：今回が障害初戦です。飛越の慣れとスタミナ面がポイントになります。")
    elif total_h_cnt == 1:
        badges.append(("障害2戦目", "#7c3aed", "#f5f3ff"))
        if cur_ctype:
            badges.append((f"{target_venue}({cur_ctype})", "#047857", "#ecfdf5"))
        headline_parts.append("飛越慣れが見込める障害2戦目")
        if h_runs:
            h0 = h_runs[0]
            rk_txt = "競走中止" if h0["is_fall"] else f"{h0['rank']}着"
            bullets.append(
                f"障害キャリア：障害2戦目（前走 {h0['venue']}{h0['distance']} {rk_txt}）。"
                "初障害を一度経験したことで飛越のスムーズさが増し、2戦目で一変する王道ローテです。"
            )
        else:
            bullets.append("障害キャリア：障害2戦目。一度障害を経験した上積みが見込めます。")
    elif h_runs:
        hw, hs, ht, ho, hpr = _stats(h_runs)
        rec_h = f"[{hw}-{hs}-{ht}-{ho}]"
        badges.append((f"障害{total_h_cnt}戦 {rec_h}", "#047857", "#ecfdf5"))
        if hpr >= 0.40 and len(h_runs) >= 3:
            headline_parts.append(f"障害実績上位{rec_h}")
        else:
            headline_parts.append(f"障害キャリア{total_h_cnt}戦{rec_h}")
        falls = sum(1 for x in h_runs if x["is_fall"])
        fall_note = f"（中止{falls}回）" if falls > 0 else "（完走安定）"
        bullets.append(
            f"障害通算成績：障害戦 {rec_h}（複勝率{int(round(hpr * 100))}%）{fall_note}。"
        )
    else:
        badges.append((f"障害経験{total_h_cnt}戦", "#047857", "#ecfdf5"))
        headline_parts.append(f"障害キャリア{total_h_cnt}戦の経験馬")
        bullets.append(f"障害キャリア：直近5走内で障害戦を{total_h_cnt}戦経験しています。")

    if h_runs:
        same_type_runs = [x for x in h_runs if _hurdle_course_type(x["venue"]) == cur_ctype and cur_ctype != ""]
        if cur_ctype:
            if same_type_runs:
                w, s, t, o, pr = _stats(same_type_runs)
                rec_ct = f"[{w}-{s}-{t}-{o}]"
                bullets.append(
                    f"障害コース系統：今回の{target_venue}は『{cur_ctype}』。同系統の障害成績は {rec_ct}（複勝率{int(round(pr * 100))}%）。"
                )
                if pr >= 0.50 and len(same_type_runs) >= 3:
                    badges.append((f"{cur_ctype}得意 {rec_ct}", "#1d4ed8", "#eff6ff"))
                    if len(headline_parts) < 2:
                        headline_parts.append(f"{cur_ctype}コース巧者{rec_ct}")
            else:
                bullets.append(
                    f"障害コース系統：今回の{target_venue}は『{cur_ctype}』で、同系統の障害コースは初出走です。"
                )

        last_run = parsed[0] if parsed else None
        if last_run:
            if not last_run["is_hurdle"]:
                bullets.append(f"ローテーション：前走は平地（{last_run['venue']}{last_run['distance']}）からの障害転向ローテです。")
                badges.append(("平地→障害転向", "#d97706", "#fffbeb"))
            else:
                prev_ctype = _hurdle_course_type(last_run["venue"])
                if prev_ctype and cur_ctype and prev_ctype != cur_ctype:
                    rote_lbl = f"{prev_ctype}→{cur_ctype}替わり"
                    bullets.append(
                        f"ローテーション：前走の{last_run['venue']}（{prev_ctype}）から今回は{target_venue}（{cur_ctype}）へのコース系統替わりです。"
                    )
                    badges.append((rote_lbl, "#0369a1", "#f0f9ff"))
                elif prev_ctype and cur_ctype and prev_ctype == cur_ctype:
                    bullets.append(
                        f"ローテーション：前走に続き同じ『{cur_ctype}』コースでの連続出走です。"
                    )

        h_corners = []
        for x in h_runs[:6]:
            if x["is_fall"]:
                continue
            m_p = re.match(r"^(\d+)", x["passing"].strip())
            if m_p:
                h_corners.append(int(m_p.group(1)))
        if len(h_corners) >= 2:
            avg_pos = float(np.mean(h_corners))
            if avg_pos <= 3.0:
                bullets.append("障害脚質：飛越のロスが少ない前目（逃げ・先行）で運べるタイプです。")
                badges.append(("障害先行型", "#dc2626", "#fef2f2"))
            elif avg_pos <= 6.5:
                bullets.append("障害脚質：中団好位で折り合い、終盤に置かれずに脚を使えるタイプです。")
            else:
                bullets.append("障害脚質：後方から飛越をリズム良くこなして終いに差し込むタイプです。")

    is_cur_heavy = any(k in str(target_cond) for k in ("稍", "重", "不"))
    if is_cur_heavy:
        target_pool = h_runs if len(h_runs) >= 2 else parsed
        heavy_runs = [x for x in target_pool if any(k in x["condition"] for k in ("稍", "重", "不"))]
        if len(heavy_runs) >= 2:
            w, s, t, o, pr = _stats(heavy_runs)
            if pr >= 0.50 and len(heavy_runs) >= 3:
                bullets.append(f"馬場適性：今走と同じ道悪（稍重〜不良）で [{w}-{s}-{t}-{o}] とパワー馬場を苦にしません。")
                badges.append((f"道悪OK [{w}-{s}-{t}-{o}]", "#0369a1", "#f0f9ff"))
            else:
                bullets.append(f"馬場適性：今走と同じ道悪（稍重〜不良）は [{w}-{s}-{t}-{o}]。")

    headline = "【障害戦分析】" + " ／ ".join(headline_parts[:2]) + "。"
    return {
        "headline": headline,
        "bullets": bullets[:5],
        "badges": badges[:4],
        "is_hurdle": True,
        "hurdle_runs": h_runs,
        "flat_runs": f_runs,
        "total_hurdle_count": total_h_cnt,
    }


def summarize_horse_tendencies(
    all_runs: list[dict],
    target_venue: str,
    target_surface: str,
    target_distance: int,
    target_date: str,
    target_cond: str,
    row: pd.Series | None = None,
) -> dict:
    """
    対象レースの条件（今回の競馬場・回り/直線系統・今回トラック＆距離帯・今回の季節・今走馬場）
    に直結する相性だけを抽出して表示する。
    ※ 今回の舞台と無関係な他場や別季節は表示しない。
    ※ サンプル数ガード（3戦以上）を設け、2戦程度で「得意・好走傾向」と断定しない。
    """
    if "障" in str(target_surface):
        return _summarize_hurdle_tendencies(
            all_runs=all_runs,
            target_venue=target_venue,
            target_distance=target_distance,
            target_date=target_date,
            target_cond=target_cond,
            row=row if row is not None else pd.Series(dtype="object"),
        )

    valid = []
    for r in all_runs:
        rk_s = str(r.get("rank", "")).strip()
        if not rk_s.isdigit():
            continue
        valid.append({
            "date": str(r.get("date_full", "")),
            "venue": str(r.get("venue", "")),
            "distance": str(r.get("distance", "")),
            "condition": str(r.get("condition", "")),
            "rank": int(rk_s),
            "passing": str(r.get("passing", "")),
            "agari": str(r.get("agari", "")),
        })

    if not valid:
        return {
            "headline": f"戦績データが少ないため、{target_venue}コースでの適性は近走内容・調教を中心にご確認ください。",
            "bullets": [],
            "badges": [],
            "is_hurdle": False,
        }

    def _stats(sub: list[dict]) -> tuple[int, int, int, int, float]:
        n = len(sub)
        w = sum(1 for x in sub if x["rank"] == 1)
        s = sum(1 for x in sub if x["rank"] == 2)
        t = sum(1 for x in sub if x["rank"] == 3)
        p_rate = (w + s + t) / n if n > 0 else 0.0
        return w, s, t, n - (w + s + t), p_rate

    surf_short = "ダ" if "ダ" in str(target_surface) else "芝"
    cur_turn = _turn_direction(target_venue)
    cur_straight = _straight_category(target_venue)
    cur_sea = _season_label(target_date.replace("-", "/"))

    bullets = []
    badges = []
    headline_parts = []
    caution_parts = []

    # 1. 今回の競馬場（同トラック優先＋全成績）
    cur_v_runs = [x for x in valid if x["venue"] == target_venue]
    cur_v_same_surf = [x for x in cur_v_runs if x["distance"].startswith(surf_short)]
    v_eval = cur_v_same_surf if cur_v_same_surf else cur_v_runs
    v_label = f"{target_venue}{surf_short}" if cur_v_same_surf else f"{target_venue}"

    if v_eval:
        w, s, t, o, pr = _stats(v_eval)
        n_v = len(v_eval)
        rec = f"[{w}-{s}-{t}-{o}]"
        if n_v >= 3 and pr >= 0.50:
            headline_parts.append(f"{v_label}コース好相性{rec}")
            bullets.append(f"コース相性：{v_label}は {rec}（複勝率{int(round(pr * 100))}%）と実績十分の舞台です。")
            badges.append((f"{v_label}得意 {rec}", "#047857", "#ecfdf5"))
        elif n_v >= 3 and (w + s + t) == 0:
            caution_parts.append(f"{v_label}コース苦戦{rec}")
            bullets.append(f"コース相性：{v_label}は {rec} と馬券圏内がなく割引材料です。")
            badges.append((f"{v_label}苦戦 {rec}", "#b45309", "#fffbeb"))
        elif n_v == 2 and (w + s + t) == 2:
            headline_parts.append(f"{v_label}で2戦2好走{rec}")
            bullets.append(f"コース相性：{v_label}は {rec}（2戦とも馬券内）と相性の良さを示しています。")
            badges.append((f"{v_label}連対圏 {rec}", "#047857", "#ecfdf5"))
        else:
            bullets.append(f"コース相性：{v_label}は {rec}（出走{n_v}戦）。")
    else:
        bullets.append(f"コース相性：{target_venue}コースは今回が初出走です。")

    # 2. 今回のコース系統（左回り / 右回り、大箱 / 小回り）
    if cur_turn:
        turn_runs = [x for x in valid if _turn_direction(x["venue"]) == cur_turn and x["distance"].startswith(surf_short)]
        if not turn_runs:
            turn_runs = [x for x in valid if _turn_direction(x["venue"]) == cur_turn]
        if len(turn_runs) >= 3:
            w, s, t, o, pr = _stats(turn_runs)
            rec = f"[{w}-{s}-{t}-{o}]"
            if pr >= 0.50:
                bullets.append(f"回り適性：{target_venue}と同じ『{cur_turn}』は {rec}（複勝率{int(round(pr * 100))}%）と得意です。")
                badges.append((f"{cur_turn}得意 {rec}", "#047857", "#ecfdf5"))
                if not headline_parts:
                    headline_parts.append(f"{cur_turn}コース得意{rec}")
            elif pr <= 0.15 and len(turn_runs) >= 4:
                bullets.append(f"回り適性：{target_venue}と同じ『{cur_turn}』は {rec}（複勝率{int(round(pr * 100))}%）とやや苦戦傾向です。")
                badges.append((f"{cur_turn}苦戦 {rec}", "#b45309", "#fffbeb"))
                if not caution_parts:
                    caution_parts.append(f"{cur_turn}はやや苦戦{rec}")
            else:
                bullets.append(f"回り適性：{target_venue}と同じ『{cur_turn}』は {rec}（複勝率{int(round(pr * 100))}%）。")
        elif len(turn_runs) > 0 and not v_eval:
            w, s, t, o, _ = _stats(turn_runs)
            bullets.append(f"回り適性：{target_venue}と同じ『{cur_turn}』はこれまで [{w}-{s}-{t}-{o}]（{len(turn_runs)}戦）。")

    if not v_eval and cur_straight:
        st_runs = [x for x in valid if _straight_category(x["venue"]) == cur_straight]
        if len(st_runs) >= 3:
            w, s, t, o, pr = _stats(st_runs)
            rec = f"[{w}-{s}-{t}-{o}]"
            if pr >= 0.50:
                bullets.append(f"コース形態：{target_venue}と同じ『{cur_straight}』コースは {rec}（複勝率{int(round(pr * 100))}%）と合います。")
            elif (w + s + t) == 0:
                bullets.append(f"コース形態：{target_venue}と同じ『{cur_straight}』コースは {rec} と未好走です。")

    # 3. 今回のトラック＆距離帯（±200m以内）
    near_dist_runs = []
    for x in valid:
        m = re.search(r"([芝ダ障])(\d{3,4})", x["distance"])
        if m and m.group(1) == surf_short and abs(int(m.group(2)) - int(target_distance)) <= 200:
            near_dist_runs.append(x)

    if near_dist_runs:
        w, s, t, o, pr = _stats(near_dist_runs)
        n_d = len(near_dist_runs)
        rec = f"[{w}-{s}-{t}-{o}]"
        if n_d >= 3 and pr >= 0.50:
            bullets.append(f"距離適性：{surf_short}{target_distance}m前後（±200m）は {rec}（複勝率{int(round(pr * 100))}%）と安定しています。")
            badges.append((f"{surf_short}{target_distance}m帯 {rec}", "#1d4ed8", "#eff6ff"))
            if len(headline_parts) < 2:
                headline_parts.append(f"{surf_short}{target_distance}m前後で安定{rec}")
        elif n_d >= 4 and (w + s + t) == 0:
            bullets.append(f"距離適性：{surf_short}{target_distance}m前後（±200m）は {rec} と結果が出ていません。")
            badges.append((f"{surf_short}{target_distance}m帯苦戦", "#b45309", "#fffbeb"))
        else:
            bullets.append(f"距離適性：{surf_short}{target_distance}m前後（±200m）は {rec}（{n_d}戦）。")
    else:
        bullets.append(f"距離適性：{surf_short}{target_distance}m前後（±200m）は今回が初距離帯です。")

    # 4. 今走と同じ季節の成績のみ（無関係な別季節は表示しない）
    if cur_sea:
        cur_sea_runs = [x for x in valid if _season_label(x["date"]) == cur_sea]
        if len(cur_sea_runs) >= 3:
            w, s, t, o, pr = _stats(cur_sea_runs)
            rec = f"[{w}-{s}-{t}-{o}]"
            if pr >= 0.50:
                bullets.append(f"時期適性：今走と同じ{cur_sea}は {rec}（複勝率{int(round(pr * 100))}%）と好走シーズンです。")
                badges.append((f"{cur_sea}好調 {rec}", "#7c3aed", "#f5f3ff"))
                if len(headline_parts) < 2:
                    headline_parts.append(f"{cur_sea}好調{rec}")
            elif (w + s + t) == 0 and len(cur_sea_runs) >= 4:
                bullets.append(f"時期適性：今走と同じ{cur_sea}は {rec} とやや不振傾向です。")
            else:
                bullets.append(f"時期適性：今走と同じ{cur_sea}は {rec}（{len(cur_sea_runs)}戦）。")

    # 5. 今走が道悪のときのみ道悪相性を表示
    is_cur_heavy = any(k in str(target_cond) for k in ("稍", "重", "不"))
    if is_cur_heavy:
        heavy_runs = [x for x in valid if any(k in x["condition"] for k in ("稍", "重", "不"))]
        if len(heavy_runs) >= 2:
            w, s, t, o, pr = _stats(heavy_runs)
            rec = f"[{w}-{s}-{t}-{o}]"
            if len(heavy_runs) >= 3 and pr >= 0.50:
                bullets.append(f"馬場相性：今走と同じ道悪（稍重〜不良）で {rec} とパワー馬場を苦にしません。")
                badges.append((f"道悪OK {rec}", "#0369a1", "#f0f9ff"))
            elif len(heavy_runs) >= 3 and (w + s + t) == 0:
                bullets.append(f"馬場相性：今走と同じ道悪（稍重〜不良）は {rec} と良馬場向きです。")
                badges.append((f"道悪苦戦 {rec}", "#b45309", "#fffbeb"))
            else:
                bullets.append(f"馬場相性：今走と同じ道悪（稍重〜不良）は {rec}。")

    # 6. 脚質傾向（通過順から推定）
    first_corners = []
    for x in valid[:8]:
        m_p = re.match(r"^(\d+)", x["passing"].strip())
        if m_p:
            first_corners.append(int(m_p.group(1)))
    if len(first_corners) >= 2:
        avg_pos = float(np.mean(first_corners))
        if avg_pos <= 2.5:
            style_txt = "逃げ・先行タイプ（前目で流れに乗れる脚質）"
            badges.append(("逃げ・先行", "#dc2626", "#fef2f2"))
        elif avg_pos <= 5.5:
            style_txt = "好位〜中団タイプ（自在に立ち回れる脚質）"
            badges.append(("好位・自在", "#d97706", "#fffbeb"))
        else:
            style_txt = "差し・追込タイプ（終いの末脚を活かす脚質）"
            badges.append(("差し・追込", "#2563eb", "#eff6ff"))
        bullets.append(f"脚質傾向：{style_txt}です。")

    if headline_parts:
        headline = f"【{target_venue}{surf_short}{target_distance}m 相性】" + " ／ ".join(headline_parts[:2]) + "。"
    elif caution_parts:
        headline = f"【{target_venue}{surf_short}{target_distance}m 相性】" + " ／ ".join(caution_parts[:2]) + "（条件面に課題あり）。"
    elif not v_eval:
        headline = f"【{target_venue}{surf_short}{target_distance}m 相性】{target_venue}は初出走。{cur_turn or '同条件'}・距離帯の実績で適性を確認してください。"
    else:
        w, s, t, o, pr = _stats(v_eval)
        headline = f"【{target_venue}{surf_short}{target_distance}m 相性】{v_label}成績 [{w}-{s}-{t}-{o}]（{len(v_eval)}戦）。大きな偏りはなく地力勝負です。"

    return {
        "headline": headline,
        "bullets": bullets[:5],
        "badges": badges[:4],
        "is_hurdle": False,
    }


def analyze_feature_contributions(
    race_df: pd.DataFrame,
    target_horse_num: int,
    model,
    feature_cols: list[str],
    category_maps: dict,
    train_model,
) -> list[dict]:
    """
    対象馬の特徴量グループを「同レース出走馬の平均／最頻値」に1グループずつ置換し、
    AI生勝率の変化量（プラス寄与・マイナス寄与）を実モデルから直接算出する。
    """
    df_reset = race_df.reset_index(drop=True)
    feat_df, _ = train_model.create_features(df_reset, category_maps=category_maps)
    feat_df = feat_df.reset_index(drop=True)
    for col in feature_cols:
        if col not in feat_df.columns:
            feat_df[col] = np.nan

    base_raw = np.clip(model.predict_proba(feat_df[feature_cols])[:, 1], 1e-6, 1.0)
    base_probs = base_raw / base_raw.sum()

    matches = np.where(df_reset["horse_num"].astype(int).to_numpy() == int(target_horse_num))[0]
    if len(matches) == 0:
        return []
    pos = int(matches[0])
    target_base_prob = float(base_probs[pos])

    row_src = df_reset.iloc[pos]
    feat_src = feat_df.iloc[pos]

    p1_s = _fmt_rank_opt(row_src.get("prev1_rank"))
    p2_s = _fmt_rank_opt(row_src.get("prev2_rank"))
    p3_s = _fmt_rank_opt(row_src.get("prev3_rank"))
    rank_desc = "過去走データなし（海外・初出走等）" if (p1_s == "-" and p2_s == "-" and p3_s == "-") else f"{p1_s}→{p2_s}→{p3_s}"

    raw_td = row_src.get("prev1_time_diff")
    td_desc = "データなし" if (raw_td is None or pd.isna(raw_td)) else f"{float(raw_td):.2f}秒差"

    g1_lbl = _grade_num_to_label(feat_src.get("prev1_grade"))
    gmax_lbl = _grade_num_to_label(feat_src.get("max_prev_grade"))
    grade_desc = f"前走{g1_lbl} / 最高{gmax_lbl}"

    is_h_race = _safe_float(feat_src.get("is_hurdle_race"), 0.0) > 0.5
    is_first_h = _safe_float(feat_src.get("is_first_hurdle"), 0.0) > 0.5
    h_exp = _safe_int(feat_src.get("hurdle_exp_count"), 0)
    h_avg = feat_src.get("hurdle_prev_avg_rank", np.nan)
    if is_first_h:
        hurdle_desc = "初障害（平地から転向）"
    elif h_exp > 0:
        avg_txt = f"・平均{float(h_avg):.1f}着" if pd.notna(h_avg) else ""
        hurdle_desc = f"障害経験{h_exp}戦{avg_txt}"
    else:
        hurdle_desc = "データなし"

    jk_v = str(row_src.get("jockey_id", "-"))
    tr_v = str(row_src.get("trainer_id", "-"))
    fr_v = _safe_int(row_src.get("frame_num"), 1)
    hn_v = _safe_int(row_src.get("horse_num"), 1)
    wc_v = _safe_float(row_src.get("weight_carried"), 56.0)
    hw_v = _safe_int(row_src.get("horse_weight"), 476)
    wd_v = _safe_int(row_src.get("weight_diff"), 0)

    jockey_cols = [
        c for c in (
            "jockey_id", "jockey_win_rate", "jockey_place_rate",
            "jockey_surface_win_rate", "jockey_venue_win_rate",
            "rel_jockey_win_rate", "jockey_upgrade",
            "jockey_excess_win", "jockey_excess_place",
            "jockey_surface_excess_win", "jockey_excess_upgrade",
        )
        if c in feature_cols
    ]
    trainer_cols = [
        c for c in (
            "trainer_id", "trainer_win_rate", "trainer_place_rate",
            "trainer_excess_win", "trainer_excess_place",
        )
        if c in feature_cols
    ]
    grade_cols = [
        c for c in (
            "prev1_grade", "prev2_grade", "prev3_grade",
            "avg_prev_grade", "max_prev_grade", "grade_diff",
            "max_grade_gap", "race_avg_prev_grade", "rel_prev_grade",
            "prev1_level_score", "avg_level_score", "rel_level_score",
        )
        if c in feature_cols
    ]
    hurdle_cols = [
        c for c in ("is_first_hurdle", "hurdle_exp_count", "hurdle_prev_avg_rank", "flat_to_hurdle")
        if c in feature_cols
    ]

    groups = [
        {
            "name": "近3走の着順",
            "cols": ["past_runs_count", "prev1_rank", "prev2_rank", "prev3_rank", "avg_prev_rank", "best_prev_rank", "rank_trend", "rel_prev_rank"],
            "desc": rank_desc,
        },
        {
            "name": "レース格・レベル実績",
            "cols": grade_cols,
            "desc": grade_desc,
        },
        {
            "name": "前走タイム差",
            "cols": ["prev1_time_diff", "rel_time_diff"],
            "desc": td_desc,
        },
        {
            "name": "騎手超過実績",
            "cols": jockey_cols,
            "desc": jk_v,
        },
        {
            "name": "厩舎力",
            "cols": trainer_cols,
            "desc": tr_v,
        },
        {
            "name": "枠順・馬番",
            "cols": ["frame_num", "horse_num", "frame_ratio"],
            "desc": f"{fr_v}枠{hn_v}番",
        },
        {
            "name": "斤量・馬体",
            "cols": ["weight_carried", "horse_weight", "weight_diff", "abs_weight_diff", "weight_ratio"],
            "desc": f"{wc_v:.1f}kg / {hw_v}kg({wd_v:+d})",
        },
    ]
    if is_h_race and hurdle_cols:
        groups.insert(
            0,
            {
                "name": "障害経験・初障害",
                "cols": hurdle_cols,
                "desc": hurdle_desc,
            },
        )

    contribs = []
    for g in groups:
        mod_feat = feat_df[feature_cols].copy()
        valid_cols = [c for c in g["cols"] if c in mod_feat.columns]
        if not valid_cols:
            continue

        for c in valid_cols:
            col_idx = mod_feat.columns.get_loc(c)
            if isinstance(mod_feat[c].dtype, pd.CategoricalDtype):
                mode_vals = mod_feat[c].mode()
                if len(mode_vals) > 0:
                    mod_feat.iloc[pos, col_idx] = mode_vals.iloc[0]
            else:
                med_val = float(pd.to_numeric(mod_feat[c], errors="coerce").median())
                if np.isnan(med_val):
                    continue
                if pd.api.types.is_integer_dtype(mod_feat[c].dtype):
                    mod_feat.iloc[pos, col_idx] = int(round(med_val))
                else:
                    mod_feat[c] = mod_feat[c].astype(float)
                    mod_feat.iloc[pos, col_idx] = float(med_val)

        alt_raw = np.clip(model.predict_proba(mod_feat)[:, 1], 1e-6, 1.0)
        alt_probs = alt_raw / alt_raw.sum()
        delta_pct = (target_base_prob - float(alt_probs[pos])) * 100.0

        contribs.append({
            "factor": g["name"],
            "detail": g["desc"],
            "delta_pct": delta_pct,
        })

    contribs.sort(key=lambda x: abs(x["delta_pct"]), reverse=True)
    return contribs


def build_signal_explanation(
    row: pd.Series,
    race_df: pd.DataFrame,
    ev_threshold: float,
    exclude_fav1: bool,
) -> dict:
    """シグナル（軸・穴注目・紐候補・様子見）と信頼度の判定理由を生成する"""
    ai_rank = _safe_int(row.get("ai_rank"), 1)
    pop = _safe_int(row.get("popularity"), 1)
    win_p = _safe_float(row.get("pred_win_pct"), 0.0)
    place_p = _safe_float(row.get("pred_place_pct"), 0.0)
    ev = _safe_float(row.get("単勝期待値(EV)"), 0.0)
    odds = _safe_float(row.get("win_odds"), 10.0)
    ability = _safe_float(row.get("ability_score"), 50.0)
    sig_html = str(row.get("signal_html", ""))

    mkt_implied_pct = (0.80 / max(odds, 1.05)) * 100.0
    gap_pct = win_p - mkt_implied_pct

    if ">軸<" in sig_html:
        sig_label = "軸"
        sig_color = "#dc2626"
        sig_bg = "#fef2f2"
        main_reason = (
            f"出走{len(race_df)}頭中で実力・安定感ともにトップ評価（AI{ai_rank}位・勝率{win_p:.1f}%・"
            f"3着内率{place_p:.1f}%・能力値{ability:.1f}）のため、馬券の中心『軸』判定。"
        )
    elif ">穴注目<" in sig_html or (ev >= ev_threshold and win_p >= 4.0):
        sig_label = "穴注目"
        sig_color = "#c2410c"
        sig_bg = "#fff7ed"
        main_reason = (
            f"{pop}番人気（{odds:.1f}倍・市場評価{mkt_implied_pct:.1f}%）に対しAI勝率{win_p:.1f}%。"
            f"単勝EV {ev:.2f}（基準{ev_threshold:.2f}超）で妙味抜群のため『穴注目』判定。"
        )
    elif ">紐候補<" in sig_html or ai_rank <= 6 or place_p >= 25.0:
        sig_label = "紐候補"
        sig_color = "#2563eb"
        sig_bg = "#eff6ff"
        if ai_rank == 1 and exclude_fav1 and pop == 1:
            main_reason = "AI勝率1位ですが「1番人気除外」ONのため軸を見送り『紐候補』判定。"
        else:
            main_reason = (
                f"AI順位{ai_rank}位・3着内率{place_p:.1f}%と連対・複勝圏内の実力があり、"
                f"連系馬券の相手として押さえる『紐候補』判定（単勝EV {ev:.2f}）。"
            )
    else:
        sig_label = "様子見"
        sig_color = "#64748b"
        sig_bg = "#f8fafc"
        main_reason = (
            f"AI順位{ai_rank}位（勝率{win_p:.1f}%・3着内率{place_p:.1f}%）、単勝EV {ev:.2f}のため"
            "現オッズでは投資妙味が薄く『様子見』判定。"
        )

    if ai_rank == 1 and win_p >= 22.0:
        conf_label = "信頼度 S"
        conf_color = "#dc2626"
    elif ai_rank == 1 or (ai_rank == 2 and win_p >= 14.0):
        conf_label = "信頼度 A"
        conf_color = "#dc2626"
    elif ai_rank <= 3 and win_p >= 9.0:
        conf_label = "信頼度 B"
        conf_color = "#d97706"
    else:
        conf_label = ""
        conf_color = "#64748b"

    return {
        "sig_label": sig_label,
        "sig_color": sig_color,
        "sig_bg": sig_bg,
        "main_reason": main_reason,
        "conf_label": conf_label,
        "conf_color": conf_color,
        "mkt_implied_pct": mkt_implied_pct,
        "gap_pct": gap_pct,
    }


def render_horse_side_panel(
    race_df: pd.DataFrame,
    selected_horse_num: int,
    race_id: str,
    date_str: str,
    ev_threshold: float,
    exclude_fav1: bool,
    model,
    feature_cols: list[str],
    category_maps: dict,
    train_model,
):
    """
    出走表の右側に並ぶインライン馬詳細パネルを描画する。
    「‹ 前の馬 | 1 / N | 次の馬 ›」「✕」「シグナル根拠」「対象コース相性サマリー」「基本」「近5走」を表示。
    """
    ordered_df = race_df.sort_values("ai_rank", ascending=True).reset_index(drop=True)
    total_n = len(ordered_df)
    matches = ordered_df.index[ordered_df["horse_num"].astype(int) == int(selected_horse_num)].tolist()
    cur_idx = matches[0] if matches else 0
    row = ordered_df.iloc[cur_idx]

    h_num = _safe_int(row.get("horse_num"), 1)
    h_name = str(row.get("horse_name", "-"))
    jockey_now = str(row.get("jockey_id", "-"))
    kinryo_now = _safe_float(row.get("weight_carried"), 56.0)
    trainer_now = str(row.get("trainer_id", "-"))
    venue_now = str(row.get("venue", "東京"))
    surf_now = str(row.get("surface", "芝"))
    r_title_now = str(row.get("race_title", ""))
    is_hurdle_race = ("障" in surf_now) or ("障害" in r_title_now)
    if is_hurdle_race:
        surf_now = "障害"

    dist_now = _safe_int(row.get("distance"), 3000 if is_hurdle_race else 2000)
    cond_now = str(row.get("track_condition", "良"))
    pop_now = _safe_int(row.get("popularity"), 1)
    odds_now = _safe_float(row.get("win_odds"), 10.0)
    win_p = _safe_float(row.get("pred_win_pct"), 0.0)
    quin_p = _safe_float(row.get("pred_quinella_pct"), 0.0)
    place_p = _safe_float(row.get("pred_place_pct"), 0.0)
    ev_now = _safe_float(row.get("単勝期待値(EV)"), 0.0)

    exp = build_signal_explanation(row, ordered_df, ev_threshold=ev_threshold, exclude_fav1=exclude_fav1)

    with st.container(border=True):
        # 1. ヘッダー行（馬番・馬名・モデルバッジ・✕閉じる）
        h_c1, h_c2 = st.columns([5.2, 1.0])
        with h_c1:
            h_name_esc = html.escape(h_name)
            j_esc = html.escape(jockey_now)
            mode_pill = (
                '<span style="font-size:0.70rem; color:#047857; background:#ecfdf5; border:1px solid #6ee7b7; '
                'padding:1px 7px; border-radius:999px; font-weight:800;">障害特化分析</span>'
                if is_hurdle_race
                else '<span style="font-size:0.72rem; color:#2563eb; background:#eff6ff; border:1px solid #bfdbfe; '
                'padding:1px 7px; border-radius:999px; font-weight:700;">KAZUYAN AI</span>'
            )
            st.markdown(
                f'<div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap; margin-bottom:2px;">'
                f'<span style="font-size:1.12rem; font-weight:800; color:#0f172a;">{h_num}番 {h_name_esc}</span>'
                f'{mode_pill}'
                f'</div>'
                f'<div style="font-size:0.82rem; color:#64748b; margin-bottom:6px;">{j_esc} {kinryo_now:.1f}kg</div>',
                unsafe_allow_html=True,
            )
        with h_c2:
            if st.button("✕", key="btn_close_horse_panel", help="詳細パネルを閉じる", width="stretch"):
                st.session_state["selected_detail_horse"] = None
                try:
                    if "horse" in st.query_params:
                        del st.query_params["horse"]
                except Exception:
                    pass
                st.rerun()

        # 2. 前後の馬ナビゲーション
        nav1, nav2, nav3 = st.columns([1.6, 0.9, 1.6])
        with nav1:
            if st.button("‹ 前の馬", key="btn_panel_prev_horse", disabled=(cur_idx <= 0), width="stretch"):
                prev_h = int(ordered_df.iloc[cur_idx - 1]["horse_num"])
                st.session_state["selected_detail_horse"] = prev_h
                st.rerun()
        with nav2:
            st.markdown(
                f'<div style="text-align:center; font-weight:800; color:#1e293b; padding-top:8px; font-size:0.9rem;">{cur_idx + 1} / {total_n}</div>',
                unsafe_allow_html=True,
            )
        with nav3:
            if st.button(
                "次の馬 ›",
                key="btn_panel_next_horse",
                type="primary",
                disabled=(cur_idx >= total_n - 1),
                width="stretch",
            ):
                next_h = int(ordered_df.iloc[cur_idx + 1]["horse_num"])
                st.session_state["selected_detail_horse"] = next_h
                st.rerun()

        # 3. バッジ行
        badges = [
            f'<span style="background:#dc2626; color:#fff; font-weight:800; font-size:0.74rem; padding:3px 9px; border-radius:5px;">AI{cur_idx + 1}位</span>',
            f'<span style="background:{exp["sig_color"]}; color:#fff; font-weight:800; font-size:0.74rem; padding:3px 10px; border-radius:5px;">{html.escape(exp["sig_label"])}</span>',
        ]
        if exp["conf_label"]:
            badges.append(
                f'<span style="background:{exp["conf_color"]}; color:#fff; font-weight:800; font-size:0.74rem; padding:3px 9px; border-radius:5px;">{html.escape(exp["conf_label"])}</span>'
            )
        ev_badge_bg = "#f59e0b" if ev_now >= ev_threshold else "#475569"
        badges.append(
            f'<span style="background:{ev_badge_bg}; color:#fff; font-weight:800; font-size:0.74rem; padding:3px 9px; border-radius:5px;">単勝EV {ev_now:.2f}</span>'
        )
        badges_html = "".join(badges)

        st.markdown(
            f'<div style="display:flex; gap:6px; flex-wrap:wrap; margin:10px 0 8px 0;">{badges_html}</div>'
            f'<div style="display:flex; justify-content:space-between; align-items:center; background:#f8fafc; '
            f'border:1px solid #e2e8f0; border-radius:7px; padding:7px 11px; margin-bottom:8px; font-size:0.84rem;">'
            f'<span><strong>{pop_now}番人気</strong> ／ 単勝 <strong>{odds_now:.1f}倍</strong></span>'
            f'<span style="color:#dc2626; font-weight:800;">能力値 {_safe_float(row.get("ability_score"), 50.0):.1f}</span>'
            f'</div>'
            f'<div style="font-size:0.86rem; color:#0f172a; font-weight:700; margin-bottom:8px;">'
            f'勝率 {win_p:.1f}%、2着内率 {quin_p:.1f}%、3着内率 {place_p:.1f}%。</div>',
            unsafe_allow_html=True,
        )

        # 4. シグナル判定理由 ＆ AI評価根拠
        contribs = analyze_feature_contributions(
            race_df=ordered_df,
            target_horse_num=h_num,
            model=model,
            feature_cols=feature_cols,
            category_maps=category_maps,
            train_model=train_model,
        )
        factor_pills = []
        for c_item in contribs[:4]:
            dp = float(c_item["delta_pct"])
            if dp >= 0.1:
                c_bg, c_fg = "#fef2f2", "#dc2626"
            elif dp <= -0.1:
                c_bg, c_fg = "#eff6ff", "#1d4ed8"
            else:
                c_bg, c_fg = "#f1f5f9", "#475569"
            f_esc = html.escape(c_item["factor"])
            d_esc = html.escape(c_item["detail"])
            factor_pills.append(
                f'<div style="display:flex; justify-content:space-between; font-size:0.78rem; padding:3px 0; border-bottom:1px dashed #e2e8f0;">'
                f'<span style="color:#334155;"><strong>{f_esc}</strong>（{d_esc}）</span>'
                f'<span style="background:{c_bg}; color:{c_fg}; font-weight:800; padding:0 6px; border-radius:4px;">{dp:+.2f}%</span>'
                f'</div>'
            )
        factors_body = "".join(factor_pills)
        reason_esc = html.escape(exp["main_reason"])
        gap_txt = f"{exp['gap_pct']:+.1f}pt"

        st.markdown(
            f'<div style="background:{exp["sig_bg"]}; border-left:4px solid {exp["sig_color"]}; border-radius:6px; '
            f'padding:9px 11px; margin-bottom:12px;">'
            f'<div style="font-size:0.78rem; font-weight:800; color:{exp["sig_color"]}; margin-bottom:3px;">なぜ「{html.escape(exp["sig_label"])}」？</div>'
            f'<div style="font-size:0.81rem; color:#1e293b; line-height:1.45; margin-bottom:6px;">{reason_esc}</div>'
            f'<div style="font-size:0.75rem; color:#475569; margin-bottom:4px;">市場評価 {exp["mkt_implied_pct"]:.1f}% vs AI勝率 {win_p:.1f}%（乖離 {gap_txt}）</div>'
            f'{factors_body}'
            f'</div>',
            unsafe_allow_html=True,
        )

        # 5. Webから基本プロフィール＆全戦績取得
        with st.spinner("基本データ・コース相性を取得中..."):
            prof = fetch_horse_profile_and_past5(race_id=str(race_id), horse_num=h_num, horse_name=h_name)

        runs = prof.get("runs", [])

        # 6. 対象コース相性サマリー（今走条件のみに絞って表示）
        tendency = summarize_horse_tendencies(
            all_runs=runs,
            target_venue=venue_now,
            target_surface=surf_now,
            target_distance=dist_now,
            target_date=date_str,
            target_cond=cond_now,
            row=row,
        )
        t_head_esc = html.escape(tendency["headline"])
        t_badges_html = "".join(
            f'<span style="background:{bg_c}; color:{fg_c}; border:1px solid {fg_c}33; '
            f'font-size:0.72rem; font-weight:800; padding:2px 8px; border-radius:999px;">{html.escape(lbl)}</span>'
            for lbl, fg_c, bg_c in tendency["badges"]
        )
        t_bullets_html = "".join(
            f'<li style="margin-bottom:2px;">{html.escape(b)}</li>'
            for b in tendency["bullets"]
        )
        badges_row_div = (
            f'<div style="display:flex; gap:5px; flex-wrap:wrap; margin:5px 0 6px 0;">{t_badges_html}</div>'
            if t_badges_html else ""
        )
        bullets_ul = (
            f'<ul style="margin:4px 0 0 0; padding-left:17px; font-size:0.77rem; color:#334155; line-height:1.45;">{t_bullets_html}</ul>'
            if t_bullets_html else ""
        )
        sec_title_tend = "障害コース適性・ローテ診断" if is_hurdle_race else f"{venue_now}コース相性サマリー"
        st.markdown(
            f'<div style="font-size:0.84rem; font-weight:800; color:#192442; border-left:3.5px solid #047857; padding-left:7px; margin:6px 0 6px 0;">{html.escape(sec_title_tend)}</div>'
            '<div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:7px; padding:9px 11px; margin-bottom:12px;">'
            f'<div style="font-size:0.82rem; font-weight:800; color:#0f172a; line-height:1.45;">{t_head_esc}</div>'
            f'{badges_row_div}'
            f'{bullets_ul}'
            '</div>',
            unsafe_allow_html=True,
        )

        # 7. 基本プロフィール（障害戦の場合は「障害」「ローテ」専用行を追加）
        sex_age = prof.get("sex_age") or "-"
        trainer_disp = prof.get("trainer") or trainer_now
        sire = prof.get("sire") or ""
        bms = prof.get("bms") or ""
        blood_disp = f"父 {sire}・母父 {bms}" if (sire and bms) else (f"父 {sire}" if sire else "-")

        if runs:
            r0 = runs[0]
            prev_rk_str = str(r0.get("rank", "-"))
            prev_mark = "○ " if prev_rk_str.isdigit() and int(prev_rk_str) <= 3 else ""
            prev_disp = (
                f"{prev_mark}{prev_rk_str}着（{r0.get('venue', '')}{r0.get('distance', '')}）"
                if prev_rk_str.isdigit()
                else f"{prev_rk_str}（{r0.get('venue', '')}{r0.get('distance', '')}）"
            )

            cur_dt = _parse_date_obj(date_str.replace("-", "/"))
            prev_dt = _parse_date_obj(r0.get("date_full", ""))
            if cur_dt and prev_dt and (cur_dt - prev_dt).days > 0:
                days_gap = (cur_dt - prev_dt).days
                weeks_gap = max(0, (days_gap - 1) // 7)
                gap_disp = f"中{weeks_gap}週（中{days_gap}日）"
            else:
                gap_disp = "-"

            prev_jk = str(r0.get("jockey", "") or "").strip()
            if prev_jk and prev_jk != "-":
                if _norm_jockey_key(prev_jk) == _norm_jockey_key(jockey_now):
                    jk_disp = f"○ 継続騎乗（{jockey_now}）"
                else:
                    jk_disp = f"△ 乗り替わり（前走 {prev_jk}）"
            else:
                jk_disp = jockey_now

            num_ranks = [int(r["rank"]) for r in runs[:5] if str(r.get("rank", "")).isdigit()]
            if num_ranks:
                w_cnt = sum(1 for x in num_ranks if x == 1)
                p_cnt = sum(1 for x in num_ranks if x <= 3)
                w_rate = int(round(w_cnt / len(num_ranks) * 100))
                p_rate = int(round(p_cnt / len(num_ranks) * 100))
                recent_disp = f"直近{len(num_ranks)}走 勝率{w_rate}% / 複勝率{p_rate}%"
            else:
                recent_disp = "-"
        else:
            p1_fb_str = _fmt_rank_opt(row.get("prev1_rank"))
            prev_disp = f"{p1_fb_str}（出馬表データ）" if p1_fb_str != "-" else "海外・初出走（データなし）"
            gap_disp = "-"
            jk_disp = jockey_now
            recent_disp = "-"

        career_disp = prof.get("career") or "-"

        if is_hurdle_race:
            h_runs_list = tendency.get("hurdle_runs", [])
            tot_h = tendency.get("total_hurdle_count", 0)
            cur_ctype = _hurdle_course_type(venue_now)
            if tot_h == 0:
                hurdle_career_disp = f"初障害（平地から転向 / 今回 {venue_now}・{cur_ctype}）"
            elif h_runs_list:
                hw = sum(1 for x in h_runs_list if x["rank"] == 1)
                hs = sum(1 for x in h_runs_list if x["rank"] == 2)
                ht = sum(1 for x in h_runs_list if x["rank"] == 3)
                ho = len(h_runs_list) - (hw + hs + ht)
                hp_pct = int(round((hw + hs + ht) / len(h_runs_list) * 100))
                step_tag = "【障害2戦目】" if tot_h == 1 else f"【障害{tot_h}戦】"
                hurdle_career_disp = f"{step_tag} [{hw}-{hs}-{ht}-{ho}]（複勝率{hp_pct}%）"
            else:
                hurdle_career_disp = f"障害経験 {tot_h}戦"

            rote_disp = f"{gap_disp} / 舞台: {venue_now}({cur_ctype})" if cur_ctype else gap_disp
            basic_rows = [
                ("障害", hurdle_career_disp),
                ("ローテ", rote_disp),
                ("性齢", sex_age),
                ("厩舎", trainer_disp),
                ("血統", blood_disp),
                ("前走", prev_disp),
                ("騎手", jk_disp),
                ("通算", career_disp),
            ]
        else:
            basic_rows = [
                ("性齢", sex_age),
                ("厩舎", trainer_disp),
                ("血統", blood_disp),
                ("前走", prev_disp),
                ("間隔", gap_disp),
                ("騎手", jk_disp),
                ("近走", recent_disp),
                ("通算", career_disp),
            ]

        basic_html_rows = "".join(
            f'<tr>'
            f'<td style="color:#64748b; width:46px; padding:3px 4px; font-weight:600; vertical-align:top;">{k}</td>'
            f'<td style="color:#0f172a; padding:3px 4px; font-weight:600;">{html.escape(str(v))}</td>'
            f'</tr>'
            for k, v in basic_rows
        )
        st.markdown(
            '<div style="font-size:0.84rem; font-weight:800; color:#192442; border-left:3.5px solid #4a154b; padding-left:7px; margin:8px 0 6px 0;">基本</div>'
            f'<table style="width:100%; border-collapse:collapse; font-size:0.79rem; margin-bottom:12px;">{basic_html_rows}</table>',
            unsafe_allow_html=True,
        )

        # 8. 近5走セクション（障害戦の走は緑ハイライトで区別）
        st.markdown(
            '<div style="font-size:0.84rem; font-weight:800; color:#192442; border-left:3.5px solid #2563eb; padding-left:7px; margin:8px 0 6px 0;">近5走</div>',
            unsafe_allow_html=True,
        )

        if runs:
            ref_y = str(date_str)[:4]
            tr_parts = []
            for r in runs[:5]:
                d_s = html.escape(_short_date(r.get("date_full", ""), ref_year=ref_y))
                v_s = html.escape(str(r.get("venue", "-")))
                dist_raw_s = str(r.get("distance", "-"))
                is_h_run = dist_raw_s.startswith("障") or ("障害" in str(r.get("race_name", "")))
                row_bg_style = "background-color:#ecfdf5;" if (is_hurdle_race and is_h_run) else ""
                dist_s = html.escape(dist_raw_s)
                cond_s = html.escape(str(r.get("condition", "-")))
                rk_raw = str(r.get("rank", "-"))
                hd_raw = str(r.get("head", ""))
                rk_disp = f"{rk_raw}/{hd_raw}" if (rk_raw.isdigit() and hd_raw) else rk_raw
                if rk_raw == "1":
                    rk_style = "color:#dc2626; font-weight:900;"
                elif rk_raw == "2":
                    rk_style = "color:#ea580c; font-weight:800;"
                elif rk_raw == "3":
                    rk_style = "color:#2563eb; font-weight:800;"
                else:
                    rk_style = "color:#334155; font-weight:600;"
                pop_s = html.escape(str(r.get("popularity", "-") or "-"))
                tm_s = html.escape(str(r.get("time", "-") or "-"))
                ag_s = html.escape(str(r.get("agari", "-") or "-"))
                wt_s = html.escape(str(r.get("weight", "-") or "-"))

                tr_parts.append(
                    f'<tr style="border-bottom:1px solid #f1f5f9; {row_bg_style}">'
                    f'<td style="padding:4px 2px; color:#475569;">{d_s}</td>'
                    f'<td style="padding:4px 2px; color:#0f172a; font-weight:600;">{v_s}</td>'
                    f'<td style="padding:4px 2px; color:#0f172a;">{dist_s}</td>'
                    f'<td style="padding:4px 2px; color:#475569;">{cond_s}</td>'
                    f'<td style="padding:4px 2px; {rk_style}">{html.escape(rk_disp)}</td>'
                    f'<td style="padding:4px 2px; color:#475569;">{pop_s}</td>'
                    f'<td style="padding:4px 2px; color:#0f172a;">{tm_s}</td>'
                    f'<td style="padding:4px 2px; color:#0f172a;">{ag_s}</td>'
                    f'<td style="padding:4px 2px; color:#475569; font-size:0.71rem;">{wt_s}</td>'
                    '</tr>'
                )
            past_tbl_html = (
                '<div style="overflow-x:auto; margin-bottom:10px;">'
                '<table style="width:100%; border-collapse:collapse; font-size:0.74rem; text-align:center; white-space:nowrap;">'
                '<thead><tr style="border-bottom:1.5px solid #cbd5e1; color:#64748b; font-size:0.71rem;">'
                '<th style="padding:4px 2px;">日付</th><th style="padding:4px 2px;">場</th>'
                '<th style="padding:4px 2px;">距離</th><th style="padding:4px 2px;">馬場</th>'
                '<th style="padding:4px 2px;">着</th><th style="padding:4px 2px;">人気</th>'
                '<th style="padding:4px 2px;">タイム</th><th style="padding:4px 2px;">上り</th>'
                '<th style="padding:4px 2px;">体重</th>'
                '</tr></thead>'
                f'<tbody>{"".join(tr_parts)}</tbody>'
                '</table></div>'
            )
            st.markdown(past_tbl_html, unsafe_allow_html=True)
        else:
            st.caption("過去5走の詳細データが見つかりませんでした（海外馬・初出走、または取得制限の可能性があります）。")

        if prof.get("horse_url"):
            st.link_button("netkeibaで全戦績を見る", url=prof["horse_url"], width="stretch")
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

# 競馬場コード（JRA 10場）
VENUE_CODE_MAP = {
    "01": "札幌",
    "02": "函館",
    "03": "福島",
    "04": "新潟",
    "05": "東京",
    "06": "中山",
    "07": "中京",
    "08": "京都",
    "09": "阪神",
    "10": "小倉",
}

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "ja,en-US;q=0.9,en;q=0.8",
    "Referer": "https://race.netkeiba.com/top/",
}


def _create_session() -> requests.Session:
    s = requests.Session()
    s.headers.update(DEFAULT_HEADERS)
    return s


def _fetch_html(session: requests.Session, url: str, timeout: int = 15, referer: str | None = None) -> str:
    headers = dict(DEFAULT_HEADERS)
    if referer:
        headers["Referer"] = referer
    resp = session.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    raw = resp.content
    for enc in ("euc_jp", "utf-8", "cp932"):
        try:
            text = raw.decode(enc)
            if "競馬" in text or "出馬" in text or "レース" in text or "馬" in text or "<html" in text.lower():
                return text
        except Exception:
            continue
    return raw.decode(resp.apparent_encoding or "utf-8", errors="ignore")


def _parse_grade_from_text(title: str) -> float:
    s = str(title or "").strip()
    if not s:
        return 1.0
    if re.search(r"[\(（\[]\s*J\.?\s*G\s*1\s*[\)）\]]|[\(（\[]\s*G\s*[1ⅠI]\s*[\)）\]]|\bG1\b", s, re.IGNORECASE):
        return 5.0
    if re.search(r"[\(（\[]\s*J\.?\s*G\s*2\s*[\)）\]]|[\(（\[]\s*G\s*[2Ⅱ]\s*[\)）\]]|\bG2\b", s, re.IGNORECASE):
        return 4.0
    if re.search(r"[\(（\[]\s*J\.?\s*G\s*3\s*[\)）\]]|[\(（\[]\s*G\s*[3Ⅲ]\s*[\)）\]]|\bG3\b", s, re.IGNORECASE):
        return 3.0
    if re.search(r"[\(（\[]\s*L\s*[\)）\]]|リステッド|\(OP\)|オープン", s, re.IGNORECASE):
        return 2.0
    if re.search(r"3勝|1600万", s):
        return 1.5
    if re.search(r"2勝|1000万", s):
        return 1.2
    if re.search(r"1勝|500万", s):
        return 1.0
    if re.search(r"未勝利|新馬", s):
        return 0.5
    if re.search(r"(?:記念|カップ|ダービー|オークス|ステークス|賞|S)$", s):
        return 2.0
    return 1.0


def fetch_race_list_by_date(date_str: str) -> list[dict]:
    """指定日（YYYY-MM-DD）のJRA開催レース一覧を取得する"""
    kaisai_date = date_str.replace("-", "").strip()
    session = _create_session()
    url = f"https://race.netkeiba.com/top/race_list_sub.html?kaisai_date={kaisai_date}"
    html_text = _fetch_html(
        session,
        url,
        referer=f"https://race.netkeiba.com/top/race_list.html?kaisai_date={kaisai_date}",
    )
    soup = BeautifulSoup(html_text, "html.parser")

    races: list[dict] = []
    seen_ids: set[str] = set()

    for a in soup.select("a[href*='race_id=']"):
        href = a.get("href", "")
        m = re.search(r"race_id=(\d{12})", href)
        if not m:
            continue
        rid = m.group(1)
        if rid in seen_ids:
            continue
        venue_code = rid[4:6]
        if venue_code not in VENUE_CODE_MAP:
            continue
        seen_ids.add(rid)

        venue = VENUE_CODE_MAP[venue_code]
        race_num = int(rid[10:12])
        title_el = a.select_one(".ItemTitle")
        full_a_txt = a.get_text(" ", strip=True)
        r_title = title_el.get_text(strip=True) if title_el else full_a_txt
        r_title = re.sub(r"^\d{1,2}R\s*", "", r_title).strip()
        is_hurdle = ("障害" in r_title) or bool(re.search(r"障\s*\d{3,4}m?", full_a_txt))
        r_num_str = f"{race_num}R(障)" if is_hurdle else f"{race_num}R"
        label = f"{venue} {r_num_str} {r_title}".strip()

        races.append({
            "race_id": rid,
            "venue": venue,
            "race_num": race_num,
            "race_title": r_title,
            "is_hurdle": is_hurdle,
            "label": label,
        })

    races.sort(key=lambda x: (x["race_id"][4:6], x["race_num"]))
    return races


def _parse_past_cell(cell) -> dict | None:
    """
    shutuba_past.html の過去走セル（td.Past）1つから
    着順・タイム差・レース格・トラック種別・騎手を柔軟に抽出する。
    """
    if cell is None:
        return None
    full_text = cell.get_text(" ", strip=True)
    if not full_text or len(full_text) < 4:
        return None

    # 1. 着順の抽出（複数のDOM構造に対応）
    rank_val = np.nan
    num_el = cell.select_one("span.Num, .Data01 span.Num, .Rank")
    if num_el:
        m_r = re.search(r"(\d{1,2})", num_el.get_text(strip=True))
        if m_r:
            rank_val = float(m_r.group(1))
    if np.isnan(rank_val):
        d01 = cell.select_one(".Data01")
        if d01:
            t01 = d01.get_text(" ", strip=True)
            m_r2 = re.search(r"(?:\s|^)(\d{1,2})\s*$", t01)
            if m_r2:
                v = int(m_r2.group(1))
                if 1 <= v <= 18:
                    rank_val = float(v)
    if np.isnan(rank_val):
        m_r3 = re.search(r"(\d{1,2})着", full_text)
        if m_r3:
            rank_val = float(m_r3.group(1))

    if np.isnan(rank_val):
        return None

    # 2. レース名・グレード
    d02 = cell.select_one(".Data02")
    race_name_txt = d02.get_text(" ", strip=True) if d02 else full_text
    grade_val = _parse_grade_from_text(race_name_txt)

    # 3. トラック種別（芝 / ダート / 障害）
    surf_val = "UNKNOWN"
    d05 = cell.select_one(".Data05")
    surf_src = d05.get_text(" ", strip=True) if d05 else full_text
    if "障" in surf_src:
        surf_val = "障害"
    elif re.search(r"ダ\d{3,4}", surf_src) or "ダート" in surf_src:
        surf_val = "ダート"
    elif re.search(r"芝\d{3,4}", surf_src):
        surf_val = "芝"

    # 4. タイム差（例: (0.8), (-0.2), +1.2）
    time_diff = np.nan
    d07 = cell.select_one(".Data07")
    td_src = d07.get_text(" ", strip=True) if d07 else full_text
    m_td = re.search(r"[\(（]\s*([+-]?\d+\.\d)\s*[\)）]", td_src)
    if m_td:
        time_diff = float(m_td.group(1))
    elif rank_val == 1.0:
        time_diff = 0.0

    # 5. 前走騎手名
    jockey_txt = "UNKNOWN"
    d03 = cell.select_one(".Data03")
    if d03:
        t03 = d03.get_text(" ", strip=True)
        m_j = re.search(r"人\s+([^\s\d]+)", t03)
        if m_j:
            jockey_txt = m_j.group(1).strip()

    return {
        "rank": rank_val,
        "grade": grade_val,
        "surface": surf_val,
        "time_diff": time_diff,
        "jockey": jockey_txt,
    }


def _fetch_horse_past_from_db(session: requests.Session, horse_id: str, target_date_str: str) -> list[dict]:
    """
    shutuba_past.html で過去走が取れなかった馬向けのフォールバック。
    db.netkeiba.com/horse/result/{horse_id}/ から直近5走の着順・タイム差・馬場・騎手を取得する。
    """
    if not horse_id:
        return []
    url = f"https://db.netkeiba.com/horse/result/{horse_id}/"
    try:
        html_text = _fetch_html(session, url, timeout=10, referer=f"https://db.netkeiba.com/horse/{horse_id}/")
    except Exception:
        return []

    soup = BeautifulSoup(html_text, "html.parser")
    table = soup.select_one("table.db_h_race_results")
    if not table:
        return []

    runs: list[dict] = []
    target_ymd = target_date_str.replace("-", "/")

    for tr in table.select("tbody tr"):
        tds = tr.find_all("td")
        if len(tds) < 15:
            continue
        r_date = tds[0].get_text(strip=True)
        if r_date and target_ymd and r_date >= target_ymd:
            continue

        rank_txt = tds[11].get_text(strip=True)
        if not rank_txt.isdigit():
            continue
        rank_val = float(rank_txt)

        r_name = tds[4].get_text(strip=True)
        jockey_txt = tds[12].get_text(strip=True) or "UNKNOWN"
        dist_txt = tds[14].get_text(strip=True)

        surf_val = "UNKNOWN"
        if "障" in dist_txt:
            surf_val = "障害"
        elif "ダ" in dist_txt:
            surf_val = "ダート"
        elif "芝" in dist_txt:
            surf_val = "芝"

        time_diff = np.nan
        if len(tds) > 18:
            td_raw = tds[18].get_text(strip=True)
            try:
                time_diff = float(td_raw)
            except Exception:
                if rank_val == 1.0:
                    time_diff = 0.0

        runs.append({
            "rank": rank_val,
            "grade": _parse_grade_from_text(r_name),
            "surface": surf_val,
            "time_diff": time_diff,
            "jockey": jockey_txt,
        })
        if len(runs) >= 5:
            break

    return runs


def _apply_past_runs_to_row(row_dict: dict, runs: list[dict]) -> None:
    """抽出した過去走リスト（新しい順）をAI特徴量用の列へ格納する"""
    row_dict["valid_past_runs5"] = float(len(runs))
    row_dict["past_hurdle_runs5"] = float(sum(1 for x in runs if x.get("surface") == "障害"))

    for idx_p in range(1, 4):
        if len(runs) >= idx_p:
            r = runs[idx_p - 1]
            row_dict[f"prev{idx_p}_rank"] = r["rank"]
            row_dict[f"prev{idx_p}_grade"] = r["grade"]
            row_dict[f"prev{idx_p}_surface"] = r["surface"]
            if idx_p == 1:
                row_dict["prev1_time_diff"] = r["time_diff"]
                row_dict["prev1_jockey_id"] = r["jockey"]
        else:
            row_dict[f"prev{idx_p}_rank"] = np.nan
            row_dict[f"prev{idx_p}_grade"] = np.nan
            row_dict[f"prev{idx_p}_surface"] = "UNKNOWN"
            if idx_p == 1:
                row_dict["prev1_time_diff"] = np.nan
                row_dict["prev1_jockey_id"] = "UNKNOWN"


def _fetch_real_odds_api(session: requests.Session, race_id: str) -> dict:
    """
    netkeiba のオッズAPIから単勝・馬連・ワイド・馬単・三連複の実オッズを取得する。
    """
    out = {
        "win_odds_map": {},
        "pair_odds_df": None,
        "exacta_odds_df": None,
        "trio_odds_df": None,
        "has_real_win": False,
        "has_real_multi": False,
    }
    referer = f"https://race.netkeiba.com/odds/index.html?race_id={race_id}"

    def _call_api(api_type: str) -> dict | None:
        url = (
            "https://race.netkeiba.com/api/api_get_jra_odds.html"
            f"?pid=api_get_jra_odds&input=UTF-8&output=json&race_id={race_id}&type={api_type}&action=init&sort=odds&compress=0"
        )
        try:
            resp = session.get(url, headers={**DEFAULT_HEADERS, "Referer": referer}, timeout=10)
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, dict) and data.get("data"):
                return data["data"].get("odds", {})
        except Exception:
            return None
        return None

    # type=1: 単勝(1)
    d1 = _call_api("1")
    if isinstance(d1, dict) and isinstance(d1.get("1"), dict):
        for k_uma, val_list in d1["1"].items():
            try:
                u_int = int(k_uma)
                o_val = float(val_list[0])
                if o_val > 1.0:
                    out["win_odds_map"][u_int] = o_val
            except Exception:
                continue
        if out["win_odds_map"]:
            out["has_real_win"] = True

    # type=4: 馬連(4), type=5: ワイド(5)
    d4 = _call_api("4")
    d5 = _call_api("5")
    uma_map, wide_map = {}, {}
    if isinstance(d4, dict) and isinstance(d4.get("4"), dict):
        for k_comb, val_list in d4["4"].items():
            if len(k_comb) == 4 and k_comb.isdigit():
                try:
                    c_key = f"{int(k_comb[:2]):02d}-{int(k_comb[2:]):02d}"
                    uma_map[c_key] = float(val_list[0])
                except Exception:
                    continue
    if isinstance(d5, dict) and isinstance(d5.get("5"), dict):
        for k_comb, val_list in d5["5"].items():
            if len(k_comb) == 4 and k_comb.isdigit():
                try:
                    c_key = f"{int(k_comb[:2]):02d}-{int(k_comb[2:]):02d}"
                    o_min = float(val_list[0])
                    o_max = float(val_list[1]) if len(val_list) > 1 and val_list[1] else o_min
                    wide_map[c_key] = round((o_min + o_max) / 2.0, 1)
                except Exception:
                    continue
    all_pair_keys = sorted(set(uma_map.keys()) | set(wide_map.keys()))
    if all_pair_keys:
        out["pair_odds_df"] = pd.DataFrame([
            {
                "combination": ck,
                "umaren_odds": uma_map.get(ck, np.nan),
                "wide_odds": wide_map.get(ck, np.nan),
            }
            for ck in all_pair_keys
        ])
        out["has_real_multi"] = True

    # type=6: 馬単(6)
    d6 = _call_api("6")
    if isinstance(d6, dict) and isinstance(d6.get("6"), dict):
        ex_rows = []
        for k_comb, val_list in d6["6"].items():
            if len(k_comb) == 4 and k_comb.isdigit():
                try:
                    c_key = f"{int(k_comb[:2]):02d}→{int(k_comb[2:]):02d}"
                    ex_rows.append({"combination": c_key, "exacta_odds": float(val_list[0])})
                except Exception:
                    continue
        if ex_rows:
            out["exacta_odds_df"] = pd.DataFrame(ex_rows)
            out["has_real_multi"] = True

    # type=7: 三連複(7)
    d7 = _call_api("7")
    if isinstance(d7, dict) and isinstance(d7.get("7"), dict):
        tr_rows = []
        for k_comb, val_list in d7["7"].items():
            if len(k_comb) == 6 and k_comb.isdigit():
                try:
                    c_key = f"{int(k_comb[:2]):02d}-{int(k_comb[2:4]):02d}-{int(k_comb[4:]):02d}"
                    tr_rows.append({"combination": c_key, "trio_odds": float(val_list[0])})
                except Exception:
                    continue
        if tr_rows:
            out["trio_odds_df"] = pd.DataFrame(tr_rows)
            out["has_real_multi"] = True

    return out


def _fetch_race_result_ranks(session: requests.Session, race_id: str) -> dict[int, int]:
    """
    レース結果確定後であれば result.html から {馬番: 着順} の辞書を取得する。
    未発走・未確定の場合は空辞書を返す。
    """
    url = f"https://race.netkeiba.com/race/result.html?race_id={race_id}"
    try:
        html_text = _fetch_html(
            session,
            url,
            timeout=8,
            referer=f"https://race.netkeiba.com/race/shutuba.html?race_id={race_id}",
        )
    except Exception:
        return {}

    soup = BeautifulSoup(html_text, "html.parser")
    table = soup.select_one("table#All_Result_Table, table.RaceTable01")
    if not table:
        return {}

    rank_map: dict[int, int] = {}
    for tr in table.select("tr.HorseList, tbody tr"):
        rank_el = tr.select_one("td.Result_Num div.Rank, td.Result_Num")
        uma_el = tr.select_one("td.Num.Txt_C div, td.Num.Txt_C")
        if not rank_el or not uma_el:
            continue
        r_txt = re.sub(r"\D", "", rank_el.get_text(strip=True))
        u_txt = re.sub(r"\D", "", uma_el.get_text(strip=True))
        if r_txt.isdigit() and u_txt.isdigit():
            rank_map[int(u_txt)] = int(r_txt)
    return rank_map


def fetch_shutuba_and_odds(race_id: str, date_str: str) -> dict:
    """
    指定レースの出馬表（過去走含む）と全券種オッズ、および確定済みの場合は着順を取得する。
    """
    session = _create_session()
    past_url = f"https://race.netkeiba.com/race/shutuba_past.html?race_id={race_id}"
    shutuba_url = f"https://race.netkeiba.com/race/shutuba.html?race_id={race_id}"

    html_text = _fetch_html(session, past_url, referer=shutuba_url)
    soup = BeautifulSoup(html_text, "html.parser")

    # レースメタ情報
    venue = VENUE_CODE_MAP.get(str(race_id)[4:6], "東京")
    title_el = soup.select_one(".RaceName")
    race_title = title_el.get_text(" ", strip=True) if title_el else ""
    if title_el and not re.search(r"[\(（\[]\s*(?:J\.?\s*)?G[123]|[\(（\[]\s*L\s*[\)）\]]", race_title, re.IGNORECASE):
        grade_icon = title_el.select_one("span[class*='Icon_GradeType']")
        if grade_icon:
            g_classes = set(grade_icon.get("class") or [])
            if "Icon_GradeType1" in g_classes:
                race_title = f"{race_title} (G1)"
            elif "Icon_GradeType2" in g_classes:
                race_title = f"{race_title} (G2)"
            elif "Icon_GradeType3" in g_classes:
                race_title = f"{race_title} (G3)"
            elif "Icon_GradeType15" in g_classes:
                race_title = f"{race_title} (L)"

    data01_el = soup.select_one(".RaceData01")
    data01_txt = data01_el.get_text(" ", strip=True) if data01_el else ""

    m_time = re.search(r"(\d{1,2}:\d{2})", data01_txt)
    start_time = m_time.group(1) if m_time else ""

    surface = "芝"
    if "障" in data01_txt or "障害" in race_title:
        surface = "障害"
    elif "ダ" in data01_txt:
        surface = "ダート"

    m_dist = re.search(r"[芝ダ障]\s*(\d{3,4})m", data01_txt)
    distance = int(m_dist.group(1)) if m_dist else 1800

    track_condition = "良"
    for cond in ("不良", "稍重", "重", "良"):
        if cond in data01_txt:
            track_condition = cond
            break

    # メインの出馬表テーブルのみから馬ごとの行を取得（二重取得を防止）
    rows: list[dict] = []
    trs = soup.select("table.Shutuba_Past5_Table tr.HorseList, table.Shutuba_Table tr.HorseList")
    if not trs:
        trs = soup.select("tr.HorseList")
    if not trs:
        html_text = _fetch_html(session, shutuba_url, referer="https://race.netkeiba.com/top/")
        soup = BeautifulSoup(html_text, "html.parser")
        trs = soup.select("table.Shutuba_Table tr.HorseList") or soup.select("tr.HorseList")

    for tr in trs:
        tr_cls = " ".join(tr.get("class") or [])
        if "Cancel" in tr_cls:
            continue

        # 馬名・horse_id が取れない行（馬以外のダミー行・広告行など）はスキップ
        horse_a = tr.select_one(".Horse02 a, .HorseName a, a[href*='/horse/']")
        if not horse_a:
            continue
        horse_name = horse_a.get_text(strip=True)
        if not horse_name:
            continue

        horse_id = ""
        if horse_a.get("href"):
            m_hid = re.search(r"/horse/(\d+)", horse_a["href"])
            if m_hid:
                horse_id = m_hid.group(1)

        # 枠番・馬番
        waku_el = tr.select_one("td[class*='Waku']")
        umaban_el = tr.select_one("td[class*='Umaban']")
        frame_num = int(re.sub(r"\D", "", waku_el.get_text(strip=True)) or min(8, (len(rows) + 2) // 2)) if waku_el else min(8, (len(rows) + 2) // 2)
        horse_num = int(re.sub(r"\D", "", umaban_el.get_text(strip=True)) or (len(rows) + 1)) if umaban_el else (len(rows) + 1)

        # 騎手・斤量
        jockey_el = tr.select_one(".Jockey a, a[href*='/jockey/']")
        jockey_id = jockey_el.get_text(strip=True) if jockey_el else "UNKNOWN"

        weight_carried = 56.0
        jock_td = tr.select_one("td.Jockey")
        if jock_td:
            m_wc = re.search(r"(\d{2}\.\d)", jock_td.get_text(" ", strip=True))
            if m_wc:
                weight_carried = float(m_wc.group(1))
        else:
            wc_el = tr.select_one("td.Txt_C")
            if wc_el:
                m_wc = re.search(r"(\d{2}\.\d)", wc_el.get_text(strip=True))
                if m_wc:
                    weight_carried = float(m_wc.group(1))

        # 調教師
        trainer_el = tr.select_one("a[href*='/trainer/']")
        trainer_id = trainer_el.get_text(strip=True) if trainer_el else "UNKNOWN"

        # 馬体重・増減
        horse_weight = 476.0
        weight_diff = 0.0
        w_el = tr.select_one("td.Weight, .Horse05")
        if w_el:
            w_txt = w_el.get_text(" ", strip=True)
            m_hw = re.search(r"(\d{3})\s*[\(（]([+-]?\d+)[\)）]", w_txt)
            if m_hw:
                horse_weight = float(m_hw.group(1))
                weight_diff = float(m_hw.group(2))
            else:
                m_hw2 = re.search(r"(\d{3})", w_txt)
                if m_hw2:
                    horse_weight = float(m_hw2.group(1))

        # 単勝オッズ（HTML内）
        win_odds = np.nan
        odds_el = tr.select_one(".Popular span, td.Popular span, span[id^='odds-']")
        if odds_el:
            m_od = re.search(r"(\d+\.\d)", odds_el.get_text(strip=True))
            if m_od:
                win_odds = float(m_od.group(1))

        # 過去走（td.Past）のパース
        past_cells = tr.select("td.Past")
        parsed_runs: list[dict] = []
        for cell in past_cells:
            parsed = _parse_past_cell(cell)
            if parsed is not None:
                parsed_runs.append(parsed)

        row_dict = {
            "race_id": str(race_id),
            "date": str(date_str),
            "venue": venue,
            "race_title": race_title,
            "start_time": start_time,
            "surface": surface,
            "distance": distance,
            "track_condition": track_condition,
            "frame_num": frame_num,
            "horse_num": horse_num,
            "horse_name": horse_name,
            "horse_id": horse_id,
            "jockey_id": jockey_id,
            "trainer_id": trainer_id,
            "weight_carried": weight_carried,
            "horse_weight": horse_weight,
            "weight_diff": weight_diff,
            "win_odds": win_odds,
        }
        _apply_past_runs_to_row(row_dict, parsed_runs)
        rows.append(row_dict)

    # 過去走が0件だった馬について、db.netkeiba.com の個別成績ページから並列補完
    is_shinba = "新馬" in race_title
    missing_indices = [
        i for i, r in enumerate(rows)
        if (not is_shinba) and pd.isna(r.get("prev1_rank")) and r.get("horse_id")
    ]
    if missing_indices:
        with ThreadPoolExecutor(max_workers=4) as ex:
            fut_map = {
                ex.submit(_fetch_horse_past_from_db, _create_session(), rows[i]["horse_id"], date_str): i
                for i in missing_indices
            }
            for fut in as_completed(fut_map):
                idx_m = fut_map[fut]
                try:
                    fallback_runs = fut.result()
                    if fallback_runs:
                        _apply_past_runs_to_row(rows[idx_m], fallback_runs)
                except Exception:
                    pass

    # オッズAPIから最新の実オッズを取得して反映
    odds_bundle = _fetch_real_odds_api(session, race_id)
    win_odds_map = odds_bundle["win_odds_map"]

    for idx_r, r in enumerate(rows):
        u_num = int(r["horse_num"])
        if u_num in win_odds_map:
            r["win_odds"] = win_odds_map[u_num]
        elif pd.isna(r["win_odds"]) or float(r["win_odds"]) <= 1.0:
            r["win_odds"] = round(3.0 + idx_r * 2.5, 1)

    shutuba_df = pd.DataFrame(rows)
    if not shutuba_df.empty:
        shutuba_df = shutuba_df.drop_duplicates(subset=["horse_num"], keep="first")
        shutuba_df = shutuba_df.sort_values("horse_num").reset_index(drop=True)

        # レース終了済みなら確定着順を取得して列に追加
        result_ranks = _fetch_race_result_ranks(session, race_id)
        shutuba_df["actual_rank"] = shutuba_df["horse_num"].map(result_ranks)

    return {
        "shutuba_df": shutuba_df,
        "pair_odds_df": odds_bundle["pair_odds_df"],
        "exacta_odds_df": odds_bundle["exacta_odds_df"],
        "trio_odds_df": odds_bundle["trio_odds_df"],
        "has_real_win": odds_bundle["has_real_win"],
        "has_real_multi": odds_bundle["has_real_multi"],
    }
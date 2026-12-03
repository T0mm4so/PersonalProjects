import argparse
import difflib
import json
import os
import re
import unicodedata
import urllib.request
import pandas as pd

BASE_DATASETS_DIR = os.path.join("01-Football", "Datasets")
CURRENT_SEASON_SHORT = "2627"
CURRENT_SEASON_OF = "2026-27"
HISTORICAL_SEASONS = ("2223", "2324", "2425", "2526")

LEAGUE_SOURCES = {
    "SA": {"name": "Serie A", "fd_code": "I1", "of_file": "it.1.json"},
    "PL": {"name": "Premier League", "fd_code": "E0", "of_file": "en.1.json"},
    "LL": {"name": "LaLiga", "fd_code": "SP1", "of_file": "es.1.json"},
    "BL": {"name": "Bundesliga", "fd_code": "D1", "of_file": "de.1.json"},
    "L1": {"name": "Ligue 1", "fd_code": "F1", "of_file": "fr.1.json"},
}

# Mappature esplicite da nomi openfootball -> nomi football-data.co.uk
KNOWN_TEAM_OVERRIDES = {
    # Serie A
    "FC Internazionale Milano": "Inter",
    "AC Milan": "Milan",
    "AS Roma": "Roma",
    "SS Lazio": "Lazio",
    "SSC Napoli": "Napoli",
    "ACF Fiorentina": "Fiorentina",
    "Hellas Verona FC": "Verona",
    # Premier League
    "Manchester United FC": "Man United",
    "Manchester City FC": "Man City",
    "Nottingham Forest FC": "Nott'm Forest",
    "Wolverhampton Wanderers FC": "Wolves",
    "Newcastle United FC": "Newcastle",
    "Tottenham Hotspur FC": "Tottenham",
    "West Ham United FC": "West Ham",
    "Brighton & Hove Albion FC": "Brighton",
    "Leicester City FC": "Leicester",
    "Ipswich Town FC": "Ipswich",
    "Leeds United FC": "Leeds",
    # LaLiga
    "Club Atlético de Madrid": "Ath Madrid",
    "Atlético Madrid": "Ath Madrid",
    "Athletic Club": "Ath Bilbao",
    "Real Betis Balompié": "Betis",
    "RC Celta de Vigo": "Celta",
    "RCD Espanyol de Barcelona": "Espanol",
    "Deportivo Alavés": "Alaves",
    "Rayo Vallecano de Madrid": "Vallecano",
    "Real Sociedad de Fútbol": "Sociedad",
    "Real Valladolid CF": "Valladolid",
    # Bundesliga
    "FC Bayern München": "Bayern Munich",
    "Borussia Dortmund": "Dortmund",
    "Borussia Mönchengladbach": "M'gladbach",
    "Bayer 04 Leverkusen": "Leverkusen",
    "Eintracht Frankfurt": "Ein Frankfurt",
    "VfB Stuttgart": "Stuttgart",
    "SV Werder Bremen": "Werder Bremen",
    "1. FSV Mainz 05": "Mainz",
    "1. FC Union Berlin": "Union Berlin",
    "1. FC Heidenheim 1846": "Heidenheim",
    "1. FC Köln": "FC Koln",
    "FC St. Pauli": "St Pauli",
    # Ligue 1
    "Paris Saint-Germain FC": "Paris SG",
    "Olympique de Marseille": "Marseille",
    "Olympique Lyonnais": "Lyon",
    "AS Monaco FC": "Monaco",
    "LOSC Lille": "Lille",
    "Stade Rennais FC": "Rennes",
    "Stade Rennais FC 1901": "Rennes",
    "Stade Brestois 29": "Brest",
    "AS Saint-Étienne": "St Etienne",
    "RC Strasbourg Alsace": "Strasbourg",
}


def _fetch_bytes(url, timeout=20):
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Python-Updater/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _normalize(name):
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii").lower()
    s = re.sub(r"\b(fc|ac|as|ss|ssc|acf|us|uc|cf|rc|rcd|cd|ud|sd|sv|vfb|vfl|tsg|sc|fsv|bc|cfc|calcio|club|de|del|di|1907|1909|1913|1899|1846|04|05)\b", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def _build_team_mapper(of_teams, target_teams):
    """Mappa i nomi delle squadre di openfootball ai nomi usati in football-data.co.uk."""
    if not target_teams:
        return {t: KNOWN_TEAM_OVERRIDES.get(t, t) for t in of_teams}

    target_set = set(target_teams)
    norm_to_target = {_normalize(t): t for t in target_teams}
    mapping = {}

    for t in of_teams:
        if t in target_set:
            mapping[t] = t
            continue
        override = KNOWN_TEAM_OVERRIDES.get(t)
        if override and override in target_set:
            mapping[t] = override
            continue

        nt = _normalize(t)
        if nt in norm_to_target:
            mapping[t] = norm_to_target[nt]
            continue

        # Match per sottostringa normalizzata
        sub_matches = [orig for norm_k, orig in norm_to_target.items() if norm_k and (norm_k in nt or nt in norm_k)]
        if len(sub_matches) == 1:
            mapping[t] = sub_matches[0]
            continue

        # Fallback fuzzy match
        close = difflib.get_close_matches(nt, list(norm_to_target.keys()), n=1, cutoff=0.5)
        if close:
            mapping[t] = norm_to_target[close[0]]
        else:
            mapping[t] = override or t
            print(f"  [WARN] Nessun match sicuro per squadra '{t}', uso '{mapping[t]}'")

    return mapping


def download_current_stats(league="SA", season=CURRENT_SEASON_SHORT):
    code = league.strip().upper()
    src = LEAGUE_SOURCES[code]
    out_dir = os.path.join(BASE_DATASETS_DIR, code)
    os.makedirs(out_dir, exist_ok=True)

    url = f"https://www.football-data.co.uk/mmz4281/{season}/{src['fd_code']}.csv"
    out_path = os.path.join(out_dir, f"{code}_season_{season}_v1.csv")

    raw = _fetch_bytes(url)
    with open(out_path, "wb") as f:
        f.write(raw)

    df = pd.read_csv(out_path)
    print(f"[OK] {src['name']} stats ({season}): {len(df)} partite salvate in {out_path}")
    return out_path


def download_historical_stats(league="SA", seasons=HISTORICAL_SEASONS):
    code = league.strip().upper()
    src = LEAGUE_SOURCES[code]
    out_dir = os.path.join(BASE_DATASETS_DIR, code)
    os.makedirs(out_dir, exist_ok=True)

    paths = []
    for s in seasons:
        url = f"https://www.football-data.co.uk/mmz4281/{s}/{src['fd_code']}.csv"
        out_name = f"{code}_season_{s}_v2.csv" if (code == "SA" and s == "2526") else f"{code}_season_{s}.csv"
        out_path = os.path.join(out_dir, out_name)
        raw = _fetch_bytes(url)
        with open(out_path, "wb") as f:
            f.write(raw)
        df = pd.read_csv(out_path)
        print(f"[OK] {src['name']} storico ({s}): {len(df)} partite salvate in {out_path}")
        paths.append(out_path)
    return paths


def download_schedule(league="SA", season_of=CURRENT_SEASON_OF, season_short=CURRENT_SEASON_SHORT):
    code = league.strip().upper()
    src = LEAGUE_SOURCES[code]
    out_dir = os.path.join(BASE_DATASETS_DIR, code)
    os.makedirs(out_dir, exist_ok=True)

    url = f"https://raw.githubusercontent.com/openfootball/football.json/master/{season_of}/{src['of_file']}"
    data = json.loads(_fetch_bytes(url).decode("utf-8"))
    matches = data.get("matches", [])

    # Legge i nomi squadra di riferimento dal file stats corrente (se presente)
    stats_path = os.path.join(out_dir, f"{code}_season_{season_short}_v1.csv")
    target_teams = []
    if os.path.exists(stats_path):
        df_stats = pd.read_csv(stats_path)
        target_teams = sorted(set(df_stats["HomeTeam"].dropna()).union(df_stats["AwayTeam"].dropna()))

    of_teams = sorted(set([m["team1"] for m in matches] + [m["team2"] for m in matches]))
    team_map = _build_team_mapper(of_teams, target_teams)

    rows = []
    for m in matches:
        rnd_match = re.search(r"(\d+)", str(m.get("round", "")))
        g = int(rnd_match.group(1)) if rnd_match else None
        h = team_map[m["team1"]]
        a = team_map[m["team2"]]
        score = m.get("score")
        if isinstance(score, dict):
            ft = score.get("ft")
        elif isinstance(score, list) and len(score) == 2:
            ft = score
        else:
            ft = None
        if ft is not None and len(ft) == 2:
            fthg, ftag = float(ft[0]), float(ft[1])
            ftr = "H" if fthg > ftag else ("A" if fthg < ftag else "D")
        else:
            fthg, ftag, ftr = None, None, None
        rows.append({
            "Date": m.get("date"),
            "giornata": g,
            "HomeTeam": h,
            "AwayTeam": a,
            "FTHG": fthg,
            "FTAG": ftag,
            "FTR": ftr,
        })

    df = pd.DataFrame(rows).sort_values(["giornata", "Date", "HomeTeam"]).reset_index(drop=True)
    out_path = os.path.join(out_dir, f"{code}_season_{season_short}.csv")
    df.to_csv(out_path, index=False)
    print(f"[OK] {src['name']} calendario ({season_of}): {len(df)} partite salvate in {out_path}")
    return out_path


def update_league(league="SA", include_historical=False):
    code = league.strip().upper()
    if code not in LEAGUE_SOURCES:
        raise ValueError(f"Campionato '{league}' non supportato. Scegli tra: {', '.join(LEAGUE_SOURCES)}")

    print(f"\n=== Aggiornamento {LEAGUE_SOURCES[code]['name']} ({code}) ===")
    if include_historical:
        download_historical_stats(code)
    download_current_stats(code)
    download_schedule(code)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scarica e aggiorna i dataset calcistici per uno o piu campionati.")
    parser.add_argument("--league", default="SA", help="Codice campionato: SA, PL, LL, BL, L1 (default: SA)")
    parser.add_argument("--all", action="store_true", help="Aggiorna tutti i 5 campionati")
    parser.add_argument("--historical", action="store_true", help="Scarica anche le stagioni storiche 22/23 -> 25/26")
    args = parser.parse_args()

    if args.all:
        for lg in LEAGUE_SOURCES:
            update_league(lg, include_historical=args.historical)
    else:
        update_league(args.league, include_historical=args.historical)

import SA_functions
import pandas as pd
import numpy as np
import xgboost as xgb
from xgboost import XGBRegressor
import os
import json
import joblib

base_path = os.path.join("01-Football", "Datasets")
models_path = os.path.join("01-Football", "Models")
MAX_GOALS = 15

LEAGUE_ALIASES = {
    "SA": ("SA", "Serie A"),
    "SERIE_A": ("SA", "Serie A"),
    "SERIEA": ("SA", "Serie A"),
    "LL": ("LL", "LaLiga"),
    "LALIGA": ("LL", "LaLiga"),
    "PL": ("PL", "Premier League"),
    "PREMIER": ("PL", "Premier League"),
    "BL": ("BL", "Bundesliga"),
    "BUNDESLIGA": ("BL", "Bundesliga"),
    "L1": ("L1", "Ligue 1"),
    "LIGUE1": ("L1", "Ligue 1"),
}


def get_league_config(league="SA"):
    key = league.strip().upper().replace(" ", "_")
    prefix, display_name = LEAGUE_ALIASES.get(key, (key, key))

    data_dir = os.path.join(base_path, prefix)
    model_dir = os.path.join(models_path, prefix)

    if prefix == "SA":
        return {
            "prefix": "SA",
            "name": display_name,
            "data_dir": data_dir,
            "model_dir": model_dir,
            "historical_raw": [
                "SA_season_2223.csv",
                "SA_season_2324.csv",
                "SA_season_2425.csv",
                "SA_season_2526_v2.csv",
            ],
            "historical_clean": [
                "SA_serieA_2223_clean_new.csv",
                "SA_serieA_2324_clean_new.csv",
                "SA_serieA_2425_clean_new.csv",
                "SA_serieA_2526_clean_new.csv",
            ],
            "current_stats": "SA_season_2627_v1.csv",
            "current_schedule": "SA_season_2627.csv",
            "current_clean": "SA_serieA_2627_clean_new.csv",
            "cols_file": os.path.join(model_dir, "SA_colonne_xgb_with_shots.pkl"),
            "model_home": os.path.join(model_dir, "SA_model_home_with_shots.model"),
            "model_away": os.path.join(model_dir, "SA_model_away_with_shots.model"),
        }

    s2526_v2 = f"{prefix}_season_2526_v2.csv"
    s2526_file = s2526_v2 if os.path.exists(os.path.join(data_dir, s2526_v2)) else f"{prefix}_season_2526.csv"

    return {
        "prefix": prefix,
        "name": display_name,
        "data_dir": data_dir,
        "model_dir": model_dir,
        "historical_raw": [
            f"{prefix}_season_2223.csv",
            f"{prefix}_season_2324.csv",
            f"{prefix}_season_2425.csv",
            s2526_file,
        ],
        "historical_clean": [
            f"{prefix}_2223_clean_new.csv",
            f"{prefix}_2324_clean_new.csv",
            f"{prefix}_2425_clean_new.csv",
            f"{prefix}_2526_clean_new.csv",
        ],
        "current_stats": f"{prefix}_season_2627_v1.csv",
        "current_schedule": f"{prefix}_season_2627.csv",
        "current_clean": f"{prefix}_2627_clean_new.csv",
        "cols_file": os.path.join(model_dir, f"{prefix}_colonne_xgb_with_shots.pkl"),
        "model_home": os.path.join(model_dir, f"{prefix}_model_home_with_shots.model"),
        "model_away": os.path.join(model_dir, f"{prefix}_model_away_with_shots.model"),
    }


def _load_current_season_with_schedule(cfg, n, giornata):
    df_curr = pd.read_csv(os.path.join(cfg["data_dir"], cfg["current_stats"]))
    schedule_path = os.path.join(cfg["data_dir"], cfg["current_schedule"])
    if os.path.exists(schedule_path):
        df_sched = pd.read_csv(schedule_path)
        played_pairs = set(zip(df_curr["HomeTeam"], df_curr["AwayTeam"]))
        is_unplayed = [
            (h, a) not in played_pairs
            for h, a in zip(df_sched["HomeTeam"], df_sched["AwayTeam"])
        ]
        df_sched = df_sched[is_unplayed]
        df_sched = df_sched[df_sched["giornata"] >= giornata]
        df_curr = pd.concat([df_curr, df_sched], ignore_index=True)
    return SA_functions.modify_DB(df_curr, n, giornata)


def pred_with_current_season(n, giornata, UnderOver, createDB, league="SA"):
    cfg = get_league_config(league)
    if createDB:
        df_curr = pd.read_csv(os.path.join(cfg["data_dir"], cfg["current_stats"]))
        df = SA_functions.modify_DB(df_curr, n, giornata)
        out_name = cfg["current_clean"]
        df.to_csv(os.path.join(cfg["data_dir"], out_name), index=False)
        print(f"file : {out_name} salvato correttamente")

    df_curr = pd.read_csv(os.path.join(cfg["data_dir"], cfg["current_clean"]))
    dfNextMatch = df_curr[df_curr["giornata"] == giornata]
    df_curr = df_curr[df_curr["giornata"] < giornata]
    db = SA_functions.result_matchday(df_curr, giornata, dfNextMatch)
    #SA_functions.prob_winner_poisson(db, MAX_GOALS)
    for i in UnderOver:
        SA_functions.prob_under_over_x(i, db, MAX_GOALS)


def pred_train_5_season(n, giornata, UnderOver, createDB, createModel, league="SA"):
    cfg = get_league_config(league)
    if createDB:
        for raw_name, clean_name in zip(cfg["historical_raw"], cfg["historical_clean"]):
            raw_df = pd.read_csv(os.path.join(cfg["data_dir"], raw_name))
            df = SA_functions.modify_DB(raw_df, n, giornata)
            df.to_csv(os.path.join(cfg["data_dir"], clean_name), index=False)
            print(f"file : {clean_name} salvato correttamente")

    df_curr = _load_current_season_with_schedule(cfg, n, giornata)
    dfNextMatch = df_curr[df_curr["giornata"] == giornata]
    df_curr = df_curr[df_curr["giornata"] < giornata]

    if createModel:
        os.makedirs(cfg["model_dir"], exist_ok=True)
        hist_dfs = [pd.read_csv(os.path.join(cfg["data_dir"], name)) for name in cfg["historical_clean"]]
        df_past = pd.concat(hist_dfs + [df_curr], ignore_index=True)
        model_home, model_away, x = SA_functions.train(df_past)
        joblib.dump(x, cfg["cols_file"])
        model_home.save_model(cfg["model_home"])
        model_away.save_model(cfg["model_away"])
        print(f"modello {cfg['name']} allenato con successo")

    colonne_di_riferimento = joblib.load(cfg["cols_file"])
    model_home = XGBRegressor()
    model_away = XGBRegressor()
    model_home.load_model(cfg["model_home"])
    model_away.load_model(cfg["model_away"])

    db = SA_functions.result_matchday(df_curr, giornata, dfNextMatch, model_home, model_away, colonne_di_riferimento)
    for i in UnderOver:
        SA_functions.prob_under_over_x(i, db, MAX_GOALS)
    SA_functions.prob_winner_poisson(db, MAX_GOALS)
    return


def predict_matchday_json(n, giornata, under_over=(0.5, 1.5, 2.5, 3.5), output_path=None, league="SA"):
    cfg = get_league_config(league)
    df_curr = _load_current_season_with_schedule(cfg, n, giornata)
    df_next = df_curr[df_curr["giornata"] == giornata].copy()

    colonne_di_riferimento = joblib.load(cfg["cols_file"])
    model_home = XGBRegressor()
    model_away = XGBRegressor()
    model_home.load_model(cfg["model_home"])
    model_away.load_model(cfg["model_away"])

    X_num = df_next[SA_functions.features]
    X_team = pd.get_dummies(df_next[['HomeTeam', 'AwayTeam']], columns=['HomeTeam', 'AwayTeam'], drop_first=True)
    X_final = pd.concat([X_num, X_team], axis=1).reindex(columns=colonne_di_riferimento, fill_value=0)

    df_next['xGH'] = np.maximum(0, model_home.predict(X_final))
    df_next['xGA'] = np.maximum(0, model_away.predict(X_final))

    matches = []
    for _, row in df_next.iterrows():
        xgh = float(row['xGH'])
        xga = float(row['xGA'])

        vh, va, draw = 0.0, 0.0, 0.0
        uo_probs = {str(th): {"under": 0.0, "over": 0.0} for th in under_over}

        for i in range(MAX_GOALS):
            for j in range(MAX_GOALS):
                prob = float(SA_functions.poisson(i, xgh) * SA_functions.poisson(j, xga))
                if i > j:
                    vh += prob
                elif i < j:
                    va += prob
                else:
                    draw += prob

                for th in under_over:
                    if i + j > th:
                        uo_probs[str(th)]["over"] += prob
                    elif i + j < th:
                        uo_probs[str(th)]["under"] += prob

        matches.append({
            "date": str(row["Date"]),
            "home_team": row["HomeTeam"],
            "away_team": row["AwayTeam"],
            "xg_home": round(xgh, 2),
            "xg_away": round(xga, 2),
            "probabilities_1x2": {
                "home": round(vh * 100, 2),
                "draw": round(draw * 100, 2),
                "away": round(va * 100, 2),
            },
            "under_over": {
                k: {
                    "under": round(v["under"] * 100, 2),
                    "over": round(v["over"] * 100, 2),
                }
                for k, v in uo_probs.items()
            },
        })

    payload = {
        "league": cfg["name"],
        "league_code": cfg["prefix"],
        "season": "2026/27",
        "giornata": int(giornata),
        "matches": matches,
    }
    json_str = json.dumps(payload, indent=2, ensure_ascii=False)

    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(json_str)

    return json_str


if __name__ == "__main__":
    # Esempi league: "SA" (Serie A), "LL" (LaLiga), "PL" (Premier League), "BL" (Bundesliga), "L1" (Ligue 1)
    #pred_with_current_season([3, 5, 10], 14, [0.5, 1.5, 2.5], createDB=0, league="SA")
    pred_train_5_season([3, 5, 10], 14, [0.5, 1.5, 2.5, 3.5], createDB=0, createModel=0, league="SA")

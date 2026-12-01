import SA_functions
import pandas as pd
import numpy as np
import xgboost as xgb
from xgboost import XGBRegressor
import os
import json
import joblib

base_path = r'01-Football\DatasetSA'
MAX_GOALS = 15

def pred_with_current_season(n, giornata, UnderOver, createDB):
    if createDB:
        df2627 = pd.read_csv(os.path.join(base_path, 'season_2627_v1.csv'))
        i = 26
        df = SA_functions.modify_DB(df2627, n, giornata)
        df.to_csv(os.path.join(base_path, f"serieA_{i}{i+1}_clean_new.csv"), index=False)
        print(f"file : serieA_{i}{i+1}_clean_new.csv salvato correttamente")

    df2627 = pd.read_csv(os.path.join(base_path, 'serieA_2627_clean_new.csv'))
    dfNextMatch = df2627[df2627["giornata"] == giornata]
    df2627 = df2627[df2627["giornata"] < giornata]
    db = SA_functions.result_matchday(df2627, giornata, dfNextMatch)
    #SA_functions.prob_winner_poisson(db, MAX_GOALS)
    for i in UnderOver:
        SA_functions.prob_under_over_x(i, db, MAX_GOALS)

def pred_train_5_season(n, giornata, UnderOver, createDB, createModel):
    if createDB:
        df2223 = pd.read_csv(os.path.join(base_path, 'season_2223.csv'))
        df2324 = pd.read_csv(os.path.join(base_path, 'season_2324.csv'))
        df2425 = pd.read_csv(os.path.join(base_path, 'season_2425.csv'))
        df2526 = pd.read_csv(os.path.join(base_path, 'season_2526_v2.csv'))

        i = 22
        for db in [df2223, df2324, df2425, df2526]:
            df = SA_functions.modify_DB(db, n, giornata)
            df.to_csv(os.path.join(base_path, f"serieA_{i}{i+1}_clean_new.csv"), index=False)
            print(f"file : serieA_{i}{i+1}_clean_new.csv salvato correttamente")
            i = i + 1

    df2627 = pd.read_csv(os.path.join(base_path, 'season_2627_v1.csv'))
    df2627_plus = pd.read_csv(os.path.join(base_path, 'season_2627.csv'))
    df2627_plus = df2627_plus[df2627_plus["giornata"] >= giornata]
    df2627 = pd.concat([df2627, df2627_plus], ignore_index=True)
    df2627 = SA_functions.modify_DB(df2627, n, giornata)

    dfNextMatch = df2627[df2627["giornata"] == giornata]
    df2627 = df2627[df2627["giornata"] < giornata]

    if createModel:
        df2223 = pd.read_csv(os.path.join(base_path, 'serieA_2223_clean_new.csv'))
        df2324 = pd.read_csv(os.path.join(base_path, 'serieA_2324_clean_new.csv'))
        df2425 = pd.read_csv(os.path.join(base_path, 'serieA_2425_clean_new.csv'))
        df2526 = pd.read_csv(os.path.join(base_path, 'serieA_2526_clean_new.csv'))
        df_past = pd.concat([df2223, df2324, df2425, df2526, df2627], ignore_index=True)
        model_home, model_away, x = SA_functions.train(df_past)
        joblib.dump(x, '01-Football/Models/colonne_xgb_with_shots.pkl')
        #finetuned_home, finetuned_away = SA_functions.fine_tuning(df2627, model_home, model_away)
        model_home.save_model("01-Football/Models/model_current_season_home_with_shots.model")
        model_away.save_model("01-Football/Models/model_current_season_away_with_shots.model")
        print("modello allenato con successo")

    colonne_di_riferimento = joblib.load('01-Football/Models/colonne_xgb_with_shots.pkl')
    model_home = XGBRegressor()
    model_away = XGBRegressor()
    model_home.load_model("01-Football/Models/model_current_season_home_with_shots.model")
    model_away.load_model("01-Football/Models/model_current_season_away_with_shots.model")

    #AGGIUNGERE TRAINIG FEAUTERES
    db = SA_functions.result_matchday(df2627, giornata, dfNextMatch, model_home, model_away, colonne_di_riferimento)
    for i in UnderOver:
        SA_functions.prob_under_over_x(i, db, MAX_GOALS)
    SA_functions.prob_winner_poisson(db, MAX_GOALS)
    return

def predict_matchday_json(n, giornata, under_over=(0.5, 1.5, 2.5, 3.5), output_path=None):
    df2627 = pd.read_csv(os.path.join(base_path, 'season_2627_v1.csv'))
    df2627_plus = pd.read_csv(os.path.join(base_path, 'season_2627.csv'))
    df2627_plus = df2627_plus[df2627_plus["giornata"] >= giornata]
    df2627 = pd.concat([df2627, df2627_plus], ignore_index=True)
    df2627 = SA_functions.modify_DB(df2627, n, giornata)

    df_next = df2627[df2627["giornata"] == giornata].copy()

    colonne_di_riferimento = joblib.load('01-Football/Models/colonne_xgb_with_shots.pkl')
    model_home = XGBRegressor()
    model_away = XGBRegressor()
    model_home.load_model("01-Football/Models/model_current_season_home_with_shots.model")
    model_away.load_model("01-Football/Models/model_current_season_away_with_shots.model")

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
    #pred_with_current_season([3, 5, 10], 14, [0.5, 1.5, 2.5], createDB=0)
    pred_train_5_season([3, 5, 10], 14, [0.5, 1.5, 2.5, 3.5], createDB=0, createModel=0)
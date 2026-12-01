import SA_functions
import pandas as pd
import xgboost as xgb
from xgboost import XGBRegressor
import os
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

if __name__ == "__main__":
    #pred_with_current_season([3, 5, 10], 14, [0.5, 1.5, 2.5], createDB=0)
    pred_train_5_season([3, 5, 10], 14, [0.5, 1.5, 2.5, 3.5], createDB=0, createModel=0)
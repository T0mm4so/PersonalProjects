import SA_functions
import pandas as pd
import xgboost as xgb
from xgboost import XGBRegressor
import os
import joblib
base_path = '01-Football\DatasetSA'
MAX_GOALS = 15

def pred_with_current_season(n, giornata, UnderOver, createDB):
    if createDB:
        df2526 = pd.read_csv('01-Football/DatasetSA/season-2526.csv')
        i = 25
        df = SA_functions.modify_DB(df2526, n, giornata)
        df.to_csv(r"./01-Football/DatasetSA/serieA_"+f"{i}"+f"{i+1}"+"_clean_new.csv", index=False)
        print("file : "+"serieA_"+f"{i}"+f"{i+1}"+"_clean.csv"+" salvato correttamente")

    df2526 = pd.read_csv(os.path.join(base_path, 'serieA_2526_clean_new.csv'))
    dfNextMatch = df2526[df2526["giornata"] == giornata]
    df2526 = df2526[df2526["giornata"] < giornata]
    db = SA_functions.result_matchday(df2526, giornata, dfNextMatch)
    #SA_functions.prob_winner_poisson(db, MAX_GOALS)
    for i in UnderOver:
        SA_functions.prob_under_over_x(i, db, MAX_GOALS)

def pred_train_4_season(n, giornata, UnderOver, createDB, createModel):
    if createDB:
        df2223 = pd.read_csv('01-Football/DatasetSA/season-2223.csv')
        df2324 = pd.read_csv('01-Football/DatasetSA/season-2324.csv')
        df2425 = pd.read_csv('01-Football/DatasetSA/season-2425.csv')
        #df2526 = pd.read_csv('02-SerieA/DatasetSA/season_2526_complete.csv')
        #df2526_plus = pd.read_csv('02-SerieA/DatasetSA/season-2526.csv')
        #df2526_plus = df2526_plus[df2526_plus["giornata"] >= giornata]
        #df2526 = pd.concat([df2526, df2526_plus], ignore_index=True)

        i=22
        for db in [df2223, df2324, df2425]:
            #print(i)
            df = SA_functions.modify_DB(db, n, 15)
            df.to_csv(r"./01-Football/DatasetSA/serieA_"+f"{i}"+f"{i+1}"+"_clean_new.csv", index=False)
            print("file : "+"serieA_"+f"{i}"+f"{i+1}"+"_clean.csv"+" salvato correttamente")
            i = i+1
    
    df2526 = pd.read_csv(os.path.join(base_path, 'season_2526_complete.csv'))
    df2526_plus = pd.read_csv('01-Football/DatasetSA/season-2526.csv')
    df2526_plus = df2526_plus[df2526_plus["giornata"] >= giornata]
    df2526 = pd.concat([df2526, df2526_plus], ignore_index=True)
    df2526 = SA_functions.modify_DB(df2526, n, 15)

    dfNextMatch = df2526[df2526["giornata"] == giornata]
    df2526 = df2526[df2526["giornata"] < giornata]
    #Devi utilizzare il db vecchio per avere i dati per la giornaa corrente perchè il nuovo db non ha questa features, si ferma all'ultima giornata
    #serve una funzione a parte molto probabilmente
    if createModel:
        df2223 = pd.read_csv(os.path.join(base_path, 'serieA_2223_clean_new.csv'))
        df2324 = pd.read_csv(os.path.join(base_path, 'serieA_2324_clean_new.csv'))
        df2425 = pd.read_csv(os.path.join(base_path, 'serieA_2425_clean_new.csv'))
        df_past = pd.concat([df2223, df2324, df2425, df2526], ignore_index=True)
        model_home, model_away, x = SA_functions.train(df_past)
        joblib.dump(x, '01-Football/models/colonne_xgb_with_shots.pkl')
        #finetuned_home, finetuned_away = SA_functions.fine_tuning(df2526, model_home, model_away)
        model_home.save_model("01-Football/models/model_current_season_home_with_shots.model")
        model_away.save_model("01-Football/models/model_current_season_away_with_shots.model")
        print("modello allenato con successo")
        
    colonne_di_riferimento = joblib.load('01-Football/models/colonne_xgb_with_shots.pkl')
    model_home = XGBRegressor()
    model_away = XGBRegressor()
    model_home.load_model("01-Football/models/model_current_season_home_with_shots.model")
    model_away.load_model("01-Football/models/model_current_season_away_with_shots.model")

    #AGGIUNGERE TRAINIG FEAUTERES
    db = SA_functions.result_matchday(df2526, 15, dfNextMatch, model_home, model_away, colonne_di_riferimento)
    for i in UnderOver:
        SA_functions.prob_under_over_x(i, db, MAX_GOALS)
    SA_functions.prob_winner_poisson(db, MAX_GOALS)
    return

if __name__ == "__main__":
    #pred_with_current_season([3, 5, 10], 15, [0.5, 1.5, 2.5], createDB=0, createModel=0)
    pred_train_4_season([3, 5, 10], 16, [0.5, 1.5, 2.5, 3.5], createDB=0, createModel=0)
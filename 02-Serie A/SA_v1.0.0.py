import pandas as pd
import numpy as np
from xgboost import XGBRegressor
import os
import math
from scipy.stats import poisson as psn
import SA_functions

def train(df_all):    
    features = [
        'giornata', 'HP', 'AP', 'PCH', 'PCA', 'MH', 'MA',
        'PL3MH', 'PL3MA', 'GF3MH', 'GF3MA', 'GS3MH', 'GS3MA',
        'PL5MH', 'PL5MA', 'GF5MH', 'GF5MA', 'GS5MH', 'GS5MA',
        'PL10MH', 'PL10MA', 'GF10MH', 'GF10MA', 'GS10MH', 'GS10MA',
    ]
    
    X = df_all[features]
    
    # Prepara le feature dummy (X_team)
    X_team = pd.get_dummies(df_all[['HomeTeam', 'AwayTeam']], columns=['HomeTeam', 'AwayTeam'], drop_first=True)
    X = pd.concat([X, X_team], axis=1)

    y_home = df_all['FTHG']
    model_home = XGBRegressor(
        n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8,
        colsample_bytree=0.8, min_child_weight=3, gamma=0.5,
        objective="count:poisson",
        eval_metric="rmse"
    )
    model_home.fit(X, y_home)

    y_away = df_all['FTAG']
    model_away = XGBRegressor(
        n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8,
        colsample_bytree=0.8, min_child_weight=3, gamma=0.5,
        objective="count:poisson",
        eval_metric="rmse"
    )
    model_away.fit(X, y_away)
    
    # Restituisce entrambi i modelli e le feature
    return model_home, model_away, X.columns.tolist()

def result_matchday(df_input, giornata, dfnextMatch):
    model_home, model_away, training_features = train(df_input)

    numerical_features = [
        'giornata', 'HP', 'AP', 'PCH', 'PCA', 'MH', 'MA',
        'PL3MH', 'PL3MA', 'GF3MH', 'GF3MA', 'GS3MH', 'GS3MA',
        'PL5MH', 'PL5MA', 'GF5MH', 'GF5MA', 'GS5MH', 'GS5MA',
        'PL10MH', 'PL10MA', 'GF10MH', 'GF10MA', 'GS10MH', 'GS10MA',
    ]
    
    # Prepara le feature di previsione (dfNextMatch)
    X_num = dfNextMatch[numerical_features]
    X_team = pd.get_dummies(dfNextMatch[['HomeTeam', 'AwayTeam']], columns=['HomeTeam', 'AwayTeam'], drop_first=True)
    X_predict = pd.concat([X_num, X_team], axis=1)

    X_final = X_predict.reindex(columns=training_features, fill_value=0)

    predicted_home = model_home.predict(X_final)
    predicted_away = model_away.predict(X_final)
    
    dfNextMatch['xGH'] = np.maximum(0, predicted_home) 
    dfNextMatch['xGA'] = np.maximum(0, predicted_away) 

    # Stampa i risultati
    print("\n Goal previsti (Expected Goals - xG)")
    print("Home       | Away       | xG Home | xG Away")
    print("---------------------------------------------")
    for _, row in dfNextMatch.iterrows():
        print(f"{row['HomeTeam']:<10} | {row['AwayTeam']:<10} | "
              f"{row['xGH']:.2f}    | {row['xGA']:.2f}")
        
    return dfNextMatch


def prob_winner_poisson(db, max_goals):
    for index, row in db.iterrows():
        VH = 0.0
        VA = 0.0
        PAH = 0.0

        xGH = row["xGH"]
        xGA = row["xGA"]

        for i in range(max_goals):
            for j in range(max_goals):
                
                prob = poisson(i, xGH) * poisson(j, xGA)
                
                if i > j:
                    VH += prob
                elif i < j:
                    VA += prob
                else:
                    PAH += prob
        
        db.loc[index, "VH"] = VH*100
        db.loc[index, "VA"] = VA*100
        db.loc[index, "PAH"] = PAH*100
        db.loc[index, "Ptot"] = (PAH + VA + VH)*100

    # Stampa i risultati
    print("\nProbabilità vittoria)")
    print("Home       | Away       | P Home   | P Away   | P Draw")
    print("--------------------------------------------------------")
    for _, row in dfNextMatch.iterrows():
        print(f"{row['HomeTeam']:<10} | {row['AwayTeam']:<10} | "
              f"{row['VH']:.2f}    | {row['VA']:.2f}    | {row['PAH']:.2f}")    
            
    return

def poisson(k, lba):
    #p = pow(lba,k)*pow(math.e, (-1)*lba)/math.factorial(k)
    #p = (lba ** k) * math.exp(-lba) / math.factorial(k)
    p = psn.pmf(k, lba)
    return p

if __name__ == "__main__":
    base_path = '02-Serie A\DatasetSA'

    #df2223 = pd.read_csv(os.path.join(base_path, 'serieA_2223_clean_new.csv'))
    #df2324 = pd.read_csv(os.path.join(base_path, 'serieA_2324_clean_new.csv'))
    #df2425 = pd.read_csv(os.path.join(base_path, 'serieA_2425_clean_new.csv'))
    df2526 = pd.read_csv(os.path.join(base_path, 'serieA_2526_clean_new2.csv'))
    dfNextMatch = pd.read_csv(os.path.join(base_path, 'serieA_2526_next_match_2.csv'))
    #df_complete = pd.concat([df2223, df2324, df2425, df2526], ignore_index=True)

    db = result_matchday(df2526, 14, dfNextMatch)
    prob_winner_poisson(db, 15)
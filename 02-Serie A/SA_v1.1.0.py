import pandas as pd
import numpy as np
from xgboost import XGBRegressor
import os

def train(df_all, giornata):
    features = [
        'giornata',
        'FTR_I',
        'HP',
        'AP',
        'PCH',
        'PCA',
        'MH',
        'MA',
        'PL3MH',
        'PL3MA',
        'GF3MH',
        'GF3MA',
        'GS3MH',
        'GS3MA',
        'PL5MH',
        'PL5MA',
        'GF5MH',
        'GF5MA',
        'GS5MH',
        'GS5MA',
        'PL15MH',
        'PL15MA',
        'GF15MH',
        'GF15MA',
        'GS15MH',
        'GS15MA'
    ]
    X = df_all[features]
    y = df_all[['FTHG', 'FTAG']]

    X_with_team = pd.get_dummies(df_all[['HomeTeam', 'AwayTeam']], columns=['HomeTeam', 'AwayTeam'], drop_first=True)
    X = pd.concat([X, X_with_team], axis=1)

    model = XGBRegressor(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss"
    )
    model.fit(X, y)
    return model, X.columns.tolist()

def result_matchday(df_input, giornata, dfnextMatch):
    model, training_features = train(df_input, giornata)

    numerical_features = [
        'giornata', 'FTR_I', 'HP', 'AP', 'PCH', 'PCA', 'MH', 'MA',
        'PL3MH', 'PL3MA', 'GF3MH', 'GF3MA', 'GS3MH', 'GS3MA',
        'PL5MH', 'PL5MA', 'GF5MH', 'GF5MA', 'GS5MH', 'GS5MA',
        'PL15MH', 'PL15MA', 'GF15MH', 'GF15MA', 'GS15MH', 'GS15MA'
    ]
    X_num = dfNextMatch[numerical_features]
    
    X_team = pd.get_dummies(dfNextMatch[['HomeTeam', 'AwayTeam']], 
                            columns=['HomeTeam', 'AwayTeam'], 
                            drop_first=True)
    
    X_predict = pd.concat([X_num, X_team], axis=1)

    # Questo aggiunge le colonne mancanti (con 0) e rimuove quelle in eccesso (se ci sono)
    X_final = X_predict.reindex(columns=training_features, fill_value=0)

    predicted_goals = model.predict(X_final) 
    dfNextMatch[['xGH', 'xGA']] = predicted_goals

    # Stampa i risultati
    print("\n Goal previsti (Expected Goals - xG)")
    print("Home       | Away       | xG Home | xG Away")
    print("---------------------------------------------")
    for _, row in dfNextMatch.iterrows():
        print(f"{row['HomeTeam']:<10} | {row['AwayTeam']:<10} | "
              f"{row['xGH']:.2f}    | {row['xGA']:.2f}")

if __name__ == "__main__":
    base_path = '02-Serie A\DatasetSA'

    df2223 = pd.read_csv(os.path.join(base_path, 'serieA_2223_clean.csv'))
    df2324 = pd.read_csv(os.path.join(base_path, 'serieA_2324_clean.csv'))
    df2425 = pd.read_csv(os.path.join(base_path, 'serieA_2425_clean.csv'))
    df2526 = pd.read_csv(os.path.join(base_path, 'serieA_2526_clean.csv'))
    dfNextMatch = pd.read_csv(os.path.join(base_path, 'serieA_2526_next_match.csv'))
    df_complete = pd.concat([df2223, df2324, df2425, df2526], ignore_index=True)

    result_matchday(df_complete, 14, dfNextMatch)
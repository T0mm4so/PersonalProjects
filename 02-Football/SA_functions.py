import pandas as pd
import numpy as np
from xgboost import XGBRegressor
import xgboost as xgb
from scipy.stats import poisson as psn
features = [
        'giornata', 'HP', 'AP', 'PCH', 'PCA', 'MH', 'MA',
        'PL3MH', 'PL3MA', 'GF3MH', 'GF3MA', 'GS3MH', 'GS3MA',
        'PL5MH', 'PL5MA', 'GF5MH', 'GF5MA', 'GS5MH', 'GS5MA',
        'PL10MH', 'PL10MA', 'GF10MH', 'GF10MA', 'GS10MH', 'GS10MA',
        'TF3MH', 'TF3MA', 'TS3MH', 'TS3MA', 'TFP3MH', 'TFP3MA', 'TSP3MH', 'TSP3MA',
        'TF5MH', 'TF5MA', 'TS5MH', 'TS5MA', 'TFP5MH', 'TFP5MA', 'TSP5MH', 'TSP5MA',
        'TF10MH', 'TF10MA', 'TS10MH', 'TS10MA', 'TFP10MH', 'TFP10MA', 'TSP10MH', 'TSP10MA'
    ]
#'HS', 'AS', 'HST', 'AST'

squadre_correnti = [
    "Inter", "Milan", "Juventus", "Atalanta", "Bologna", "Roma",
    "Lazio", "Napoli", "Torino", "Genoa", "Pisa", "Cagliari",
    "Verona", "Empoli", "Fiorentina", "Lecce", "Sassuolo",
    "Udinese", "Cremonese", "Parma"
]

def train(df_all):    
    #per features vedi variabile globale
    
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
    
    return model_home, model_away, X.columns.tolist()

def result_matchday(df_input, giornata, dfnextMatch, model_home, model_away, trainig_features):
    #model_home, model_away, training_features = train(df_input)

    #per features vedi variabile globale
    
    # Prepara le feature di previsione (dfNextMatch)
    X_num = dfnextMatch[features]
    X_team = pd.get_dummies(dfnextMatch[['HomeTeam', 'AwayTeam']], columns=['HomeTeam', 'AwayTeam'], drop_first=True)
    X_predict = pd.concat([X_num, X_team], axis=1)

    X_final = X_predict.reindex(columns=trainig_features, fill_value=0)

    predicted_home = model_home.predict(X_final)
    predicted_away = model_away.predict(X_final)
    
    dfnextMatch['xGH'] = np.maximum(0, predicted_home) 
    dfnextMatch['xGA'] = np.maximum(0, predicted_away) 

    # Stampa i risultati
    print("\n Goal previsti (Expected Goals - xG)")
    print("Home       | Away       | xG Home | xG Away")
    print("---------------------------------------------")
    for _, row in dfnextMatch.iterrows():
        print(f"{row['HomeTeam']:<10} | {row['AwayTeam']:<10} | "
              f"{row['xGH']:.2f}    | {row['xGA']:.2f}")
        
    return dfnextMatch

def add_form(db, df_long_norm, n):

    df_long = df_long_norm.drop_duplicates(subset=["giornata", "Team"], keep='last')
    form_col = f"Form{n}"
    df_long[form_col] = (
        df_long.groupby("Team")["Points"]
        .transform(lambda s: s.shift().rolling(n, min_periods=2).mean().fillna(0).round(2))
    )
    
    form = df_long.set_index(["giornata", "Team"])[form_col]
    db[f"PL{n}MH"] = db.apply(lambda row: form.loc[(row["giornata"], row["HomeTeam"])], axis=1)
    db[f"PL{n}MA"] = db.apply(lambda row: form.loc[(row["giornata"], row["AwayTeam"])], axis=1)
    
    df_long[f"FormGF{n}"] = (
        df_long.groupby("Team")["GoalFatti"]
        .transform(lambda s: s.shift().rolling(n, min_periods=2).mean().fillna(0).round(2))
    )
    form_gf = df_long.set_index(["giornata", "Team"])[f"FormGF{n}"]
    db[f"GF{n}MH"] = db.apply(lambda row: form_gf.loc[(row["giornata"], row["HomeTeam"])], axis=1)
    db[f"GF{n}MA"] = db.apply(lambda row: form_gf.loc[(row["giornata"], row["AwayTeam"])], axis=1)

    df_long[f"FormGS{n}"] = (
        df_long.groupby("Team")["GoalSubiti"]
        .transform(lambda s: s.shift().rolling(n, min_periods=2).mean().fillna(0).round(2))
    )
    form_gs = df_long.set_index(["giornata", "Team"])[f"FormGS{n}"]
    db[f"GS{n}MH"] = db.apply(lambda row: form_gs.loc[(row["giornata"], row["HomeTeam"])], axis=1)
    db[f"GS{n}MA"] = db.apply(lambda row: form_gs.loc[(row["giornata"], row["AwayTeam"])], axis=1)

    #TODO: tiri fatti/subiti + on target fatti/subiti

    #Tiri fatti
    df_long[f"FormTF{n}"] = (
        df_long.groupby("Team")["TiriFatti"]
        .transform(lambda s: s.shift().rolling(n, min_periods=2).mean().fillna(0).round(2))
    )
    form_gs = df_long.set_index(["giornata", "Team"])[f"FormTF{n}"]
    db[f"TF{n}MH"] = db.apply(lambda row: form_gs.loc[(row["giornata"], row["HomeTeam"])], axis=1)
    db[f"TF{n}MA"] = db.apply(lambda row: form_gs.loc[(row["giornata"], row["AwayTeam"])], axis=1)
    
    #Tiri subiti
    df_long[f"FormTS{n}"] = (
        df_long.groupby("Team")["TiriSubiti"]
        .transform(lambda s: s.shift().rolling(n, min_periods=2).mean().fillna(0).round(2))
    )
    form_gs = df_long.set_index(["giornata", "Team"])[f"FormTS{n}"]
    db[f"TS{n}MH"] = db.apply(lambda row: form_gs.loc[(row["giornata"], row["HomeTeam"])], axis=1)
    db[f"TS{n}MA"] = db.apply(lambda row: form_gs.loc[(row["giornata"], row["AwayTeam"])], axis=1)

    #Tiri fatti in porta
    df_long[f"FormTFP{n}"] = (
        df_long.groupby("Team")["TiriFattiPorta"]
        .transform(lambda s: s.shift().rolling(n, min_periods=2).mean().fillna(0).round(2))
    )
    form_gs = df_long.set_index(["giornata", "Team"])[f"FormTFP{n}"]
    db[f"TFP{n}MH"] = db.apply(lambda row: form_gs.loc[(row["giornata"], row["HomeTeam"])], axis=1)
    db[f"TFP{n}MA"] = db.apply(lambda row: form_gs.loc[(row["giornata"], row["AwayTeam"])], axis=1)

    #Tiri subiti in porta
    df_long[f"FormTSP{n}"] = (
        df_long.groupby("Team")["TiriSubitiPorta"]
        .transform(lambda s: s.shift().rolling(n, min_periods=2).mean().fillna(0).round(2))
    )
    form_gs = df_long.set_index(["giornata", "Team"])[f"FormTSP{n}"]
    db[f"TSP{n}MH"] = db.apply(lambda row: form_gs.loc[(row["giornata"], row["HomeTeam"])], axis=1)
    db[f"TSP{n}MA"] = db.apply(lambda row: form_gs.loc[(row["giornata"], row["AwayTeam"])], axis=1)

def modify_DB(df_csv, n, giornata):
    feature = ['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'FTR', 'HS', 'AS', 'HST', 'AST'] #Half Time Result (H=Home Win, D=Draw, A=Away Win)
    df_csv = df_csv[feature]
    db = df_csv.copy()

    block_size = 10
    db['giornata'] = (db.reset_index(drop=True).index // block_size) + 1

    #risultato intero
    db["FTR_I"] = db["FTR"].map({"H": 1, "D": 0, "A": 2})
    
    #punti in classifica delle 2 squadre
    db["HP"] = 0
    db["AP"] = 0

    #posizione in classifica delle 2 squadre
    db["PCH"] = 0
    db["PCA"] = 0

    #metà della classifica in cui si trovano le 2 squadre
    db["MH"] = 0
    db["MA"] = 0
    
    points = {}
    for i, row in db.iterrows():
        home = row["HomeTeam"]
        away = row["AwayTeam"]
    
        if home not in points:
            points[home] = 0
        if away not in points:
            points[away] = 0
    
        # Salva nel dataframe i punti PRIMA della partita
        db.loc[i, "HP"] = points[home]
        db.loc[i, "AP"] = points[away]
    
        result = row["FTR_I"]

        ranking = (
            pd.DataFrame(points.items(), columns=["Squadra", "Punti"])
                .sort_values(by="Punti", ascending=False)
                .reset_index(drop=True)
        )
        db.loc[i, "PCH"] = ranking.index[ranking["Squadra"] == home][0] + 1
        db.loc[i, "PCA"] = ranking.index[ranking["Squadra"] == away][0] + 1

        db.loc[i, "MH"] = int((ranking.index[ranking["Squadra"] == home][0])/10) + 1
        db.loc[i, "MA"] = int((ranking.index[ranking["Squadra"] == away][0])/10) + 1
    
        if result == 1:
            points[home] += 3
        elif result == 2:
            points[away] += 3
        else:
            points[home] += 1
            points[away] += 1


    
    # punti delle squadre nelle ultime n partite (3,7,15)
    df_home = db[["giornata", "HomeTeam", "FTR_I", "FTHG", "FTAG", "HS", "AS", "HST", "AST"]].copy()
    df_home["Team"] = df_home["HomeTeam"]
    df_home["Points"] = df_home["FTR_I"].map({1:3, 0:1, 2:0})
    df_home["GoalFatti"] = df_home["FTHG"]
    df_home["GoalSubiti"] = df_home["FTAG"]
    df_home["TiriFatti"] = df_home["HS"]
    df_home["TiriSubiti"] = df_home["AS"]
    df_home["TiriFattiPorta"] = df_home["HST"]
    df_home["TiriSubitiPorta"] = df_home["AST"]
    df_home = df_home[["giornata", "Team", "Points", "GoalFatti", "GoalSubiti", "TiriFatti", "TiriSubiti", "TiriFattiPorta", "TiriSubitiPorta"]]
    
    df_away = db[["giornata", "AwayTeam", "FTR_I", "FTAG", "FTHG", "HS", "AS", "HST", "AST"]].copy()
    df_away["Team"] = df_away["AwayTeam"]
    df_away["GoalFatti"] = df_away["FTAG"]
    df_away["GoalSubiti"] = df_away["FTHG"]
    df_away["TiriFatti"] = df_away["AS"]
    df_away["TiriSubiti"] = df_away["HS"]
    df_away["TiriFattiPorta"] = df_away["AST"]
    df_away["TiriSubitiPorta"] = df_away["HST"]
    df_away["Points"] = df_away["FTR_I"].map({2:3, 0:1, 1:0})
    df_away = df_away[["giornata", "Team", "Points", "GoalFatti", "GoalSubiti", "TiriFatti", "TiriSubiti", "TiriFattiPorta", "TiriSubitiPorta"]]
    
    # dataset long
    df_long = pd.concat([df_home, df_away]).sort_values(by="giornata")
    
    for i in n:
        add_form(db, df_long, i)
    
    return db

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
    print("\nProbabilita' vittoria")
    print("Home       | Away       | P Home   | P Draw   | P Away")
    print("--------------------------------------------------------")
    for _, row in db.iterrows():
        print(f"{row['HomeTeam']:<10} | {row['AwayTeam']:<10} | "
              f"{row['VH']:.2f}    | {row['PAH']:.2f}    | {row['VA']:.2f}")    
            
    return

def poisson(k, lba):
    #p = pow(lba,k)*pow(math.e, (-1)*lba)/math.factorial(k)
    #p = (lba ** k) * math.exp(-lba) / math.factorial(k)
    p = psn.pmf(k, lba)
    return p

def prob_under_over_x(x, db, max_goals):
    for index, row in db.iterrows():
        PO = 0.0
        PU = 0.0

        xGH = row["xGH"]
        xGA = row["xGA"]

        for i in range(max_goals):
            for j in range(max_goals):
                
                prob = poisson(i, xGH) * poisson(j, xGA)
                
                if i + j > x:
                    PO += prob
                elif i + j < x:
                    PU += prob
        
        db.loc[index, "Under"] = PU*100
        db.loc[index, "Over"] = PO*100

    # Stampa i risultati
    print("\nProbabilita' Under Over "+(str)(x))
    print("Home       | Away       | P Under   | P over")
    print("----------------------------------------------------")
    for _, row in db.iterrows():
        print(f"{row['HomeTeam']:<10} | {row['AwayTeam']:<10} | "
              f"{row['Under']:.2f}    | {row['Over']:.2f}    ")    
            
    return

def next_match_with_stats(dbNextMatch, giornata, db2526):
    db = pd.concat([dbNextMatch, db2526], ignore_index=True)

    return db
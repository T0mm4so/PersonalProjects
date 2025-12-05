import pandas as pd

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

def modify_DB(df_csv, n):
    features = ['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'FTR'] #Half Time Result (H=Home Win, D=Draw, A=Away Win)
    df_csv = df_csv[features]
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
    df_home = db[["giornata", "HomeTeam", "FTR_I", "FTHG", "FTAG"]].copy()
    df_home["Team"] = df_home["HomeTeam"]
    df_home["Points"] = df_home["FTR_I"].map({1:3, 0:1, 2:0})
    df_home["GoalFatti"] = df_home["FTHG"]
    df_home["GoalSubiti"] = df_home["FTAG"]
    df_home = df_home[["giornata", "Team", "Points", "GoalFatti", "GoalSubiti"]]
    
    df_away = db[["giornata", "AwayTeam", "FTR_I", "FTAG", "FTHG"]].copy()
    df_away["Team"] = df_away["AwayTeam"]
    df_away["GoalFatti"] = df_away["FTAG"]
    df_away["GoalSubiti"] = df_away["FTHG"]
    df_away["Points"] = df_away["FTR_I"].map({2:3, 0:1, 1:0})
    df_away = df_away[["giornata", "Team", "Points", "GoalFatti", "GoalSubiti"]]
    
    # dataset long
    df_long = pd.concat([df_home, df_away]).sort_values(by="giornata")
    
    for i in n:
        add_form(db, df_long, i)
    
    return db

if __name__ == "__main__":
    #df2223 = pd.read_csv('02-Serie A/DatasetSA/season-2223.csv')
    #df2324 = pd.read_csv('02-Serie A/DatasetSA/season-2324.csv')
    #df2425 = pd.read_csv('02-Serie A/DatasetSA/season-2425.csv')
    df2526 = pd.read_csv('02-Serie A/DatasetSA/season-2526.csv')

    #i=22
    #for db in [df2223, df2324, df2425, df2526]:
     #   print(i)
     #   df = modify_DB(db)
     #   df.to_csv(r"./02-Serie A/DatasetSA/serieA_"+f"{i}"+f"{i+1}"+"_clean_new2.csv", index=False)
     #   print("file : "+"serieA_"+f"{i}"+f"{i+1}"+"_clean.csv"+" salvato correttamente")
     #   i = i+1
    #print(df)

    i = 25
    df = modify_DB(df2526, [3, 5, 10])
    df.to_csv(r"./02-Serie A/DatasetSA/serieA_"+f"{i}"+f"{i+1}"+"_clean_new2.csv", index=False)
    print("file : "+"serieA_"+f"{i}"+f"{i+1}"+"_clean.csv"+" salvato correttamente")
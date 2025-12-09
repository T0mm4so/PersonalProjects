import SA_functions
import pandas as pd
import os
base_path = '02-SerieA\DatasetSA'
MAX_GOALS = 15

def pred_with_current_season(n, giornata, UnderOver, createDB):
    if createDB:
        df2526 = pd.read_csv('02-SerieA/DatasetSA/season-2526.csv')
        i = 25
        df = SA_functions.modify_DB(df2526, n, giornata)
        df.to_csv(r"./02-SerieA/DatasetSA/serieA_"+f"{i}"+f"{i+1}"+"_clean_new.csv", index=False)
        print("file : "+"serieA_"+f"{i}"+f"{i+1}"+"_clean.csv"+" salvato correttamente")

    df2526 = pd.read_csv(os.path.join(base_path, 'serieA_2526_clean_new.csv'))
    dfNextMatch = df2526[df2526["giornata"] == giornata]
    df2526 = df2526[df2526["giornata"] < giornata]
    db = SA_functions.result_matchday(df2526, giornata, dfNextMatch)
    #SA_functions.prob_winner_poisson(db, MAX_GOALS)
    for i in UnderOver:
        SA_functions.prob_under_over_x(i, db, MAX_GOALS)


def pred_with_last_3_season(n):
    df2223 = pd.read_csv('02-SerieA/DatasetSA/season-2223.csv')
    df2324 = pd.read_csv('02-SerieA/DatasetSA/season-2324.csv')
    df2425 = pd.read_csv('02-SerieA/DatasetSA/season-2425.csv')
    df2526 = pd.read_csv('02-SerieA/DatasetSA/season-2526.csv')

    i=22
    for db in [df2223, df2324, df2425, df2526]:
        #print(i)
        df = SA_functions.modify_DB(db, n)
        df.to_csv(r"./02-SerieA/DatasetSA/serieA_"+f"{i}"+f"{i+1}"+"_clean_new.csv", index=False)
        #print("file : "+"serieA_"+f"{i}"+f"{i+1}"+"_clean.csv"+" salvato correttamente")
        i = i+1
    
    df2223 = pd.read_csv(os.path.join(base_path, 'serieA_2223_clean_new.csv'))
    df2324 = pd.read_csv(os.path.join(base_path, 'serieA_2324_clean_new.csv'))
    df2425 = pd.read_csv(os.path.join(base_path, 'serieA_2425_clean_new.csv'))
    df2526 = pd.read_csv(os.path.join(base_path, 'serieA_2526_clean_new2.csv'))
    dfNextMatch = pd.read_csv(os.path.join(base_path, 'serieA_2526_next_match_2.csv'))
    df_complete = pd.concat([df2223, df2324, df2425, df2526], ignore_index=True)

    db = SA_functions.result_matchday(df_complete, 14, dfNextMatch)
    SA_functions.prob_winner_poisson(db, MAX_GOALS)

if __name__ == "__main__":
    pred_with_current_season([3, 5, 10], 15, [0.5, 1.5, 2.5], createDB=0)
    #pred_with_last_3_season([3, 5, 10])
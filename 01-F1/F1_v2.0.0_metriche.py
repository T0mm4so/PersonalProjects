import pandas as pd
import os
from fastf1.ergast import Ergast
from sklearn.ensemble import RandomForestClassifier
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report
)

#Winning probability
#-----------------------------------------------------------#
# DATASET CREATION

def get_last_3_years_results(ergast, race_name, latest_year=2025):
    results_past = []
    years_checked = []

    for yr in range(latest_year, latest_year - 3, -1):
        try:
            schedule = ergast.get_race_schedule(yr)
            schedule_df = schedule.content[0] if hasattr(schedule, 'content') else schedule
            match = schedule_df[schedule_df['raceName'].str.contains(race_name, case=False, na=False)]
            if match.empty:
                continue

            round_num = int(match['round'].iloc[0])
            temp = ergast.get_race_results(season=yr, round=round_num)
            temp = temp.content[0]
            temp['season'] = yr
            temp['race'] = match['raceName'].iloc[0].removesuffix(' Grand Prix')
            results_past.append(temp)
            years_checked.append(yr)

        except Exception as e:
            print(f" Error on {race_name} {yr}: {e}")

    if results_past:
        df_past = pd.concat(results_past, ignore_index=True)
        print(f" Found {len(results_past)} editions ({', '.join(map(str, years_checked))}) for {race_name}")
        return df_past
    else:
        print(f" No edition found for {race_name} in the last 3 years.")
        return pd.DataFrame()


def create_DF(year, ergast, lastRaceNB, n_past_seasons=3):
    """
    Crea il DataFrame per la stagione corrente + ultime n stagioni
    Calcola feature rolling e track-history per ogni gara
    """
    # --- 1. Scarico gare stagione corrente ---
    cache_dir = "cache"

    races = ergast.get_race_schedule(year)
    results = []
    features = ['round', 'race', 'driverCode', 'points', 'position', 'grid',
                'fastestLapRank', 'laps', 'constructorId']

    rename_map = {
        'position_x': 'position',
        'fastestLapRank_x': 'fastestLapRank',
        'laps_x': 'laps',
        'grid_x': 'grid',
        'constructorId_x': 'constructorId'
    }

    next_race_name = races['raceName'].iloc[lastRaceNB - 1].replace(" Grand Prix", "")
    print(f"\nProssima gara: {next_race_name}")

    for rnd, race in races['raceName'].items():
        if rnd >= lastRaceNB - 1:
            break
        temp_results = ergast.get_race_results(season=year, round=rnd + 1)
        temp = pd.DataFrame(temp_results.content[0])

        # Sprint merge
        sprint = ergast.get_sprint_results(season=year, round=rnd + 1)
        if sprint.content and sprint.description['round'][0] == rnd + 1:
            temp = pd.merge(temp, sprint.content[0], on='driverCode', how='left')
            temp['points'] = temp['points_x'].fillna(0) + temp['points_y'].fillna(0)
            temp.drop(columns=['points_x', 'points_y'], inplace=True)

        temp.rename(columns={k: v for k, v in rename_map.items() if k in temp.columns}, inplace=True)
        temp['round'] = rnd + 1
        temp['race'] = race.replace(" Grand Prix", "")
        temp['season'] = year

        results.append(temp[features + ['season']])

    df_current = pd.concat(results, ignore_index=True)

    active_drivers = set(df_current['driverCode'])
    

    past_seasons_files = [os.path.join(cache_dir, f) for f in os.listdir(cache_dir) if f.startswith("season_")]
    past_seasons = [pd.read_csv(f) for f in past_seasons_files]
    past_seasons_filtered = [df[df['driverCode'].isin(active_drivers)] for df in past_seasons]

    # --- 3. Concat totale ---
    df_all_races = pd.concat([*past_seasons_filtered, df_current], ignore_index=True)

    # --- 4. Ordinamento corretto ---
    df_all_races = df_all_races.sort_values(by=['driverCode', 'season', 'round'])

    # --- 5. Calcolo feature rolling ---
    # --- 5. Calcolo feature rolling solo su stagione corrente ---
    df_all_races['position_change'] = df_all_races['grid'] - df_all_races['position']

    # Rolling per piloti (solo dati validi)
    df_all_races['total_points'] = df_all_races.groupby('driverCode')['points'].cumsum()
    df_all_races['total_points_team'] = df_all_races.groupby('constructorId')['points'].cumsum()
    df_all_races['points_mean_3'] = df_all_races.groupby('driverCode')['points'] \
        .rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
    df_all_races['team_points_mean_3'] = df_all_races.groupby('constructorId')['points'] \
        .rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
    df_all_races['pos_mean_3'] = df_all_races.groupby('driverCode')['position'] \
        .rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
    df_all_races['poschg_mean_3'] = df_all_races.groupby('driverCode')['position_change'] \
        .rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
    df_all_races['poschg_mean_15'] = df_all_races.groupby('driverCode')['position_change'] \
        .rolling(15, min_periods=1).mean().reset_index(level=0, drop=True)
    df_all_races['team_pos_mean_3'] = df_all_races.groupby('constructorId')['position'] \
        .rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)

    # --- 6. Storico pista ---
    df_past = get_last_3_years_results(ergast, next_race_name, latest_year=year-1)
    if not df_past.empty:
        avg_track_perf = (
            df_past.groupby('driverCode')[['points', 'position']]
            .mean()
            .rename(columns={'points': 'avg_points_past_track', 'position': 'avg_pos_past_track'})
            .reset_index()
        )
        df_all_races = df_all_races.merge(avg_track_perf, on='driverCode', how='left')
    else:
        df_all_races['avg_points_past_track'] = 0
        df_all_races['avg_pos_past_track'] = 10

    return df_all_races, next_race_name


#-----------------------------------------------------------#
# TRAINING (Winning probability)

def train_winner_model(ergast, year, lastRaceNB):
    df_final, next_race_name = create_DF(year, ergast, lastRaceNB)

    features = [
        'grid', 
        'total_points',
        'points_mean_3',
        'pos_mean_3',
        'poschg_mean_3',
        'poschg_mean_15',
        'avg_points_past_track',
        'avg_pos_past_track',
        'team_points_mean_3',
        'total_points_team',
        'team_pos_mean_3'
    ]

    df_final["is_winner"] = (df_final["position"] == 1).astype(int)

    X = df_final[features]
    y = df_final["is_winner"]

    # One-hot encoding driver
    X_with_driver = pd.get_dummies(df_final[['driverCode']], columns=['driverCode'], drop_first=True)
    X = pd.concat([X, X_with_driver], axis=1)

    #TRAIN-TEST SPLIT QUI!
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )

    # Modello
    model = RandomForestClassifier(n_estimators=400, random_state=42)
    model.fit(X_train, y_train)

    #Metriche
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("\n=== MODEL PERFORMANCE ===")
    print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
    print(f"F1 Score:  {f1_score(y_test, y_pred):.4f}")
    print(f"AUC-ROC:   {roc_auc_score(y_test, y_prob):.4f}")
    print(f"MCC:       {matthews_corrcoef(y_test, y_pred):.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("\n Model succesfully trained")
    return model, next_race_name, X.columns


#-----------------------------------------------------------#
# PREDIZIONE (da qualifiche)

def predict_winner_probabilities(ergast, year, raceNumber):
    try:
        quali = ergast.get_qualifying_results(season=year, round=raceNumber)
        df_quali = quali.content[0]
        #print(df_quali['driverCode'])
    except Exception as e:
        print(f" Error in finding qualyfing datas: {e}")
        return

    df_all_races, _ = create_DF(year, ergast, lastRaceNB=raceNumber)
    model, _, train_cols = train_winner_model(ergast, year, lastRaceNB=raceNumber)

    features = [
        'grid', 
        'total_points',
        'points_mean_3',
        'pos_mean_3',
        'poschg_mean_3',
        'poschg_mean_15',
        'avg_points_past_track',
        'avg_pos_past_track',
        'team_points_mean_3',
        'total_points_team',
        'team_pos_mean_3'
    ]

    df_latest = df_all_races.sort_values(['driverCode', 'round']).groupby('driverCode').tail(1)
    
    df_input = df_latest.copy()
    df_input = df_input.merge(
        df_quali[['driverCode', 'position']],
        on='driverCode',
        how='left',
        suffixes=('', '_qual')
    )
    df_input['grid'] = df_input['position_qual'].fillna(df_input['grid'])
    df_input.drop(columns=['position_qual'], inplace=True)

    X = df_input[features]
    X_with_driver = pd.get_dummies(df_input[['driverCode']], columns=['driverCode'], drop_first=True)
    X = pd.concat([X, X_with_driver], axis=1)

    # Allineamento colonne (gestisce rookie)
    X = X.reindex(columns=train_cols, fill_value=0)

    probs = model.predict_proba(X)[:, 1]
    df_input["win_probability"] = probs

    df_input["win_probability"] *=100
    df_out = (
        df_input[['driverCode', 'constructorId', 'grid', 'win_probability']]
        .sort_values('win_probability', ascending=False)
        .reset_index(drop=True)
    )

    df_positive = (
        df_out[(df_out["win_probability"] > 0)]
        .sort_values("win_probability", ascending=False)
        .reset_index(drop=True)
    )

    print("\n Winning probability")
    print("Driver | Team | Grid | P(%)")
    print("-----------------------------------")
    for _, row in df_positive.iterrows():
        print(f"{row['driverCode']:>4} | {row['constructorId']:<10} | "
            f"{int(row['grid']):>4} | {row['win_probability']:.2f}")
    return df_out

def last_n_season_data(ergast, last_year, n_season):
    """
    Scarica e prepara i dati delle ultime n stagioni (senza calcolare feature)
    Restituisce lista di DataFrame con colonna 'season'
    """
    last_seasons = []
    features = ['round', 'race', 'driverCode', 'points', 'position', 'grid',
                'fastestLapRank', 'laps', 'constructorId']

    rename_map = {
        'position_x': 'position',
        'fastestLapRank_x': 'fastestLapRank',
        'laps_x': 'laps',
        'grid_x': 'grid',
        'constructorId_x': 'constructorId'
    }

    for year in range(last_year - n_season, last_year):
        races = ergast.get_race_schedule(year)
        results = []

        for rnd, race in races['raceName'].items():
            temp_results = ergast.get_race_results(season=year, round=rnd + 1)
            temp = pd.DataFrame(temp_results.content[0])

            # Sprint merge
            sprint = ergast.get_sprint_results(season=year, round=rnd + 1)
            if sprint.content and sprint.description['round'][0] == rnd + 1:
                temp = pd.merge(temp, sprint.content[0], on='driverCode', how='left')
                temp['points'] = temp['points_x'].fillna(0) + temp['points_y'].fillna(0)
                temp.drop(columns=['points_x', 'points_y'], inplace=True)

            temp.rename(columns={k: v for k, v in rename_map.items() if k in temp.columns}, inplace=True)

            # Metadati
            temp['round'] = rnd + 1
            temp['race'] = race.replace(" Grand Prix", "")
            temp['season'] = year

            # Evita KeyError
            for col in features:
                if col not in temp.columns:
                    temp[col] = 0

            results.append(temp[features + ['season']])

        df_all_races = pd.concat(results, ignore_index=True)
        df_all_races = df_all_races.sort_values(by=['driverCode', 'round'])
        last_seasons.append(df_all_races)
        print("stagione "+(str)(year)+" caricata")

    return last_seasons


#-----------------------------------------------------------#
# MAIN

if __name__ == "__main__":
    ergast = Ergast()
    predict_winner_probabilities(ergast, 2025, 22)

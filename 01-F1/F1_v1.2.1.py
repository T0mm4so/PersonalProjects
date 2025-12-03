import pandas as pd
from fastf1.ergast import Ergast
from sklearn.ensemble import RandomForestRegressor
import webbrowser

#Final positions
#-----------------------------------------------------------#
# SUPPORT FUNCTIONS

def show_prediction_from_qualifying(ergast, year, raceNumber):

    try:
        quali = ergast.get_qualifying_results(season=year, round=raceNumber)
        df_quali = quali.content[0]
    except Exception as e:
        print(f" Error for  {raceNumber}: {e}")
        return

    if df_quali.empty:
        print(f" No datas found for {raceNumber}.")
        return

    df_all_races, next_race_name = create_DF(year, ergast, lastRaceNB = raceNumber)

    model, X_test, df_test, next_race_name = train(ergast, year, lastRaceNB=raceNumber)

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

    df_input["Predicted_Finishing_Position_Raw"] = model.predict(X)
    df_input["Predicted_Finishing_Position"] = df_input["Predicted_Finishing_Position_Raw"].rank().astype(int)

    df_output = (
        df_input[["driverCode", "constructorId", "grid", "Predicted_Finishing_Position_Raw", "Predicted_Finishing_Position"]]
        .sort_values("Predicted_Finishing_Position")
        .reset_index(drop=True)
    )

    print(f"\n Final results prediction - ROUND {raceNumber}")
    print(df_output.to_string(index=False))

#-----------------------------------------------------------#
# DATA CREATION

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
        print(f" Found {len(results_past)} editions ({', '.join(map(str, years_checked))}) in {race_name}")
        return df_past
    else:
        print(f" No edition found for {race_name} in the last 3 years.")
        return pd.DataFrame()


def create_DF(year, ergast, lastRaceNB):
    races = ergast.get_race_schedule(year)
    results = []
    features = ['round', 'race', 'driverCode', 'points', 'position', 'grid', 'fastestLapRank', 'laps', 'constructorId']
    rename_map = {
        'position_x': 'position',
        'fastestLapRank_x': 'fastestLapRank',
        'laps_x': 'laps',
        'grid_x': 'grid',
        'constructorId_x': 'constructorId'
    }

    next_race_name = races['raceName'].iloc[lastRaceNB - 1].removesuffix(' Grand Prix')
    print(f"\n Prossima gara: {next_race_name}")

    for rnd, race in races['raceName'].items():
        if rnd >= lastRaceNB-1:
            break
        temp_results = ergast.get_race_results(season=year, round=rnd + 1)
        #print("round : "+(str)(rnd+1))
        temp = pd.DataFrame(temp_results.content[0])
        
        sprint = ergast.get_sprint_results(season=year, round=rnd + 1)
        if sprint.content and sprint.description['round'][0] == rnd + 1:
            temp = pd.merge(temp, sprint.content[0], on='driverCode', how='left')
            temp['points'] = temp['points_x'] + temp['points_y']
            temp.drop(columns=['points_x', 'points_y'], inplace=True)

        temp.rename(columns={k: v for k, v in rename_map.items() if k in temp.columns}, inplace=True)
        temp['round'] = rnd + 1
        temp['race'] = race.removesuffix(' Grand Prix')
        results.append(temp[features])

    df_all_races = pd.concat(results, ignore_index=True)
    df_all_races = df_all_races.sort_values(by=['driverCode', 'round'])

    def get_lagged_rolling_mean(series, window):
        return series.rolling(window, min_periods=1).mean().shift(1).reset_index(level=0, drop=True)
        
    df_all_races['total_points'] = df_all_races.groupby('driverCode')['points'].cumsum()
    df_all_races['total_points_team'] = df_all_races.groupby('constructorId')['points'].cumsum()
    
    df_all_races['position_change'] = df_all_races['grid'] - df_all_races['position']
    
    df_all_races['points_mean_3'] = df_all_races.groupby('driverCode')['points'].pipe(get_lagged_rolling_mean, 3)
    df_all_races['team_points_mean_3'] = df_all_races.groupby('constructorId')['points'].pipe(get_lagged_rolling_mean, 3)
    df_all_races['pos_mean_3'] = df_all_races.groupby('driverCode')['position'].pipe(get_lagged_rolling_mean, 3)
    df_all_races['poschg_mean_3'] = df_all_races.groupby('driverCode')['position_change'].pipe(get_lagged_rolling_mean, 3)
    df_all_races['poschg_mean_15'] = df_all_races.groupby('driverCode')['position_change'].pipe(get_lagged_rolling_mean, 15)
    df_all_races['team_pos_mean_3'] = df_all_races.groupby('constructorId')['position'].pipe(get_lagged_rolling_mean, 3)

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
        df_all_races['avg_pos_past_track'] = 10  # neutro

    return df_all_races, next_race_name


#-----------------------------------------------------------#
# TRAINING + PREDICTION

def train(ergast, year, lastRaceNB):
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

    df_final, next_race_name = create_DF(year, ergast, lastRaceNB)
    X = df_final[features]
    y = df_final['position']

    X_with_driver = pd.get_dummies(df_final[['driverCode']], columns=['driverCode'], drop_first=True)
    X = pd.concat([X, X_with_driver], axis=1)

    split_point = int(len(df_final) * 0.8)
    X_train = X.iloc[:split_point]
    X_test = X.iloc[split_point:]
    y_train = y.iloc[:split_point]
    y_test = y.iloc[split_point:]
    df_test = df_final.iloc[split_point:].copy()

    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    print(" Model trained succesfully")
    return model, X_test, df_test, next_race_name


if __name__ == "__main__":
    ergast = Ergast()
    show_prediction_from_qualifying(ergast, 2025, 21)   

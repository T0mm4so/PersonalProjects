#IMPORT
import pandas as pd
from fastf1.ergast import Ergast
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import webbrowser


#FUNCTIONS
#-----------------------------------------------------------------------#
#PREDICT

def get_predicted_ranking(group):
    group['Predicted_Finishing_Position'] = group['Predicted_Finishing_Position_Raw'].rank(method='min').astype(int)
    return group

def predict_model(raceNumber, model, X_test, df_test):
    predictions = model.predict(X_test)
    df_test['Predicted_Finishing_Position_Raw'] = predictions
    
    df_predicted_ranking = df_test.groupby('race').apply(get_predicted_ranking)
    
    last_race = df_predicted_ranking['race'].iloc[-1]
    final_ranking = df_predicted_ranking[df_predicted_ranking['race'] == last_race]
    final_ranking_output = final_ranking[['driverCode', 'position', 'Predicted_Finishing_Position_Raw', 'Predicted_Finishing_Position']]
    final_ranking_output = final_ranking_output.sort_values(by='Predicted_Finishing_Position')
    return final_ranking_output

def highlight_podium_2(row):
    color = (
        'background-color: gold' if row["Predicted_Finishing_Position"] == 1 else
        'background-color: silver' if row["Predicted_Finishing_Position"] == 2 else
        'background-color: #cd7f32' if row["Predicted_Finishing_Position"] == 3 else ''
    )
    return [color] * len(row)

def show_prediction(raceNumber, last_race):
    styled_ranking = (
        predict_model(last_race)
        .style
        .apply(highlight_podium_2, axis=1)
        .set_table_attributes('style="font-size: 10pt; background-color: white;"')
        .set_caption(f"PREDIZIONE CLASSIFICA F1 - {last_race}")
        .format({'Predicted_Finishing_Position_Raw': '{:.2f}'})
    )

    html_path = "prediction_table.html"
    styled_ranking.to_html(html_path)
    webbrowser.open(html_path)

#-----------------------------------------------------------------------#
#TRAINING

def get_last_3_years_results(ergast, race_name, latest_year=2025):
    results_past = []
    years_checked = []
    
    for yr in range(latest_year, latest_year - 3, -1):
        try:
            # Otteniamo il calendario di quell'anno
            schedule = ergast.get_race_schedule(int(yr))
            schedule_df = schedule.content[0] if hasattr(schedule, 'content') else schedule
            
            # Trova il round del GP (può variare da anno a anno)
            match = schedule_df[schedule_df['raceName'].str.contains(race_name, case=False, na=False)]
            if match.empty:
                print(f"⚠️ Nessun '{race_name}' nel {yr}")
                continue
            
            round_num = int(match['round'].iloc[0])
            
            # Otteniamo i risultati di gara
            temp = ergast.get_race_results(season=yr, round=round_num)
            temp = temp.content[0]
            temp['season'] = yr
            temp['race'] = match['raceName'].iloc[0].removesuffix(' Grand Prix')
            
            results_past.append(temp)
            years_checked.append(yr)

        except Exception as e:
            print(f"❌ Errore su {race_name} {yr}: {e}")

    if results_past:
        df_past = pd.concat(results_past, ignore_index=True)
        print(f"\n✅ Recuperate {len(results_past)} edizioni ({', '.join(map(str, years_checked))}) di {race_name}")
        return df_past
    else:
        print(f"\n❌ Nessuna edizione trovata per {race_name} negli ultimi 3 anni.")
        return pd.DataFrame()

def create_DF(year, ergast, lastRaceNB):
    races = ergast.get_race_schedule(int(year))
    results = []
    features = ['round', 'race', 'driverCode', 'points', 'position', 'grid', 'fastestLapRank', 'laps', 'constructorId']
    rename_map = {
        'position_x': 'position',
        'fastestLapRank_x': 'fastestLapRank',
        'laps_x': 'laps',
        'grid_x': 'grid',
        'constructorId_x': 'constructorId'
    }
    lastRace = lastRaceNB
    for rnd, race in races['raceName'].items():
        if(rnd>=lastRace):
            break
        temp = ergast.get_race_results(season=2025, round=rnd + 1)
        temp = temp.content[0]
        sprint = ergast.get_sprint_results(season=2025, round=rnd + 1)
        if sprint.content and sprint.description['round'][0] == rnd + 1:
            temp = pd.merge(temp, sprint.content[0], on='driverCode', how='left')
            
            temp['points'] = temp['points_x'] + temp['points_y']
            temp.drop(columns=['points_x', 'points_y'], inplace=True)

        temp.rename(columns={k: v for k, v in rename_map.items() if k in temp.columns}, inplace=True)

        temp['round'] = rnd + 1
        temp['race'] = race.removesuffix(' Grand Prix')
        lastRaceName = temp['race'].iloc[0]
        temp = temp[features]
        results.append(temp)

    df_all_races = pd.concat(results, ignore_index=True)
    df_all_races['total_points'] = df_all_races.groupby('driverCode')['points'].cumsum()
    df_all_races['total_points_team'] = df_all_races.groupby('constructorId')['points'].cumsum()
    df_all_races['position_change'] = df_all_races['grid'] - df_all_races['position']
    df_all_races = df_all_races.sort_values(by=['driverCode', 'round'])
    df_all_races['points_mean_3'] = df_all_races.groupby('constructorId')['points'].rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
    df_all_races['team_points_mean_3'] = df_all_races.groupby('driverCode')['points'].rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
    df_all_races['pos_mean_3'] = df_all_races.groupby('driverCode')['position'].rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
    df_all_races['poschg_mean_3'] = df_all_races.groupby('driverCode')['position_change'].rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
    df_all_races['poschg_mean_15'] = df_all_races.groupby('driverCode')['position_change'].rolling(15, min_periods=1).mean().reset_index(level=0, drop=True)
    df_all_races['team_pos_mean_3'] = df_all_races.groupby('constructorId')['position'].rolling(window=3, min_periods=1).mean().reset_index(level=0, drop=True)
    df_all_races = df_all_races.sort_values(by=['round', 'total_points'], ascending=[True, False]).reset_index(drop=True)

    df_past = get_last_3_years_results(ergast, 'United states', latest_year=lastRaceNB-1)
    avg_track_perf = (
        df_past.groupby('driverCode')[['points', 'position']]
        .mean()
        .rename(columns={'points': 'avg_points_past_track', 'position': 'avg_pos_past_track'})
        .reset_index()
    )
    df_all_races = df_all_races.merge(avg_track_perf, on='driverCode', how='left')
    
    return df_all_races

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

    print("✅ Modello addestrato con successo.")
    return model, X_test, df_test, next_race_name


#-----------------------------------------------------------------------#

#MAIN
if __name__ == "__main__":
    ergast = Ergast()
    model, X_test, df_test, next_race_name = train(ergast, 2025, 19)
    show_prediction(model, X_test, df_test, next_race_name)
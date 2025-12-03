import os
import pandas as pd
import time
from fastf1.ergast import Ergast

# Configurazione
ergast = Ergast()
years_to_download = [2022, 2023, 2024]  # stagioni vecchie
cache_dir = "cache"
os.makedirs(cache_dir, exist_ok=True)
delay = 0.8  # mezzo secondo tra le richieste

features = ['round', 'race', 'driverCode', 'points', 'position', 'grid',
            'fastestLapRank', 'laps', 'constructorId']

rename_map = {
    'position_x': 'position',
    'fastestLapRank_x': 'fastestLapRank',
    'laps_x': 'laps',
    'grid_x': 'grid',
    'constructorId_x': 'constructorId'
}

for year in years_to_download:
    cache_file = os.path.join(cache_dir, f"season_{year}.csv")
    if os.path.exists(cache_file):
        print(f"Stagione {year} già scaricata, skip.")
        continue

    print(f"Scaricando stagione {year}...")
    races = ergast.get_race_schedule(year)
    results = []

    for rnd, race in races['raceName'].items():
        # Risultati gara
        temp_results = ergast.get_race_results(season=year, round=rnd + 1)
        temp = pd.DataFrame(temp_results.content[0])
        time.sleep(delay)

        # Sprint merge
        sprint = ergast.get_sprint_results(season=year, round=rnd + 1)
        time.sleep(delay)
        if sprint.content and sprint.description['round'][0] == rnd + 1:
            temp = pd.merge(temp, sprint.content[0], on='driverCode', how='left')
            temp['points'] = temp['points_x'].fillna(0) + temp['points_y'].fillna(0)
            temp.drop(columns=['points_x', 'points_y'], inplace=True)

        temp.rename(columns={k: v for k, v in rename_map.items() if k in temp.columns}, inplace=True)

        temp['round'] = rnd + 1
        temp['race'] = race.replace(" Grand Prix", "")
        temp['season'] = year

        for col in features:
            if col not in temp.columns:
                temp[col] = 0

        results.append(temp[features + ['season']])

    df_all_races = pd.concat(results, ignore_index=True)
    df_all_races = df_all_races.sort_values(by=['driverCode', 'round'])
    df_all_races.to_csv(cache_file, index=False)
    print(f"Salvata stagione {year} in {cache_file}")

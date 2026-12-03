import os
import sys
import numpy as np
import pandas as pd
import joblib
from xgboost import XGBRegressor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import SA_functions
from SA_predictions import get_league_config

BASE_PATH = os.path.join("01-Football", "Datasets")
MODELS_PATH = os.path.join("01-Football", "Models")
MAX_GOALS = 15
ROLLING_WINDOWS = [3, 5, 10]
UNDER_OVER_THRESHOLDS = [0.5, 1.5, 2.5, 3.5]


def _poisson_probs(xgh, xga, thresholds=UNDER_OVER_THRESHOLDS):
    vh, va, draw = 0.0, 0.0, 0.0
    uo = {th: {"under": 0.0, "over": 0.0} for th in thresholds}

    for i in range(MAX_GOALS):
        for j in range(MAX_GOALS):
            p = float(SA_functions.poisson(i, xgh) * SA_functions.poisson(j, xga))
            if i > j:
                vh += p
            elif i < j:
                va += p
            else:
                draw += p

            for th in thresholds:
                if i + j > th:
                    uo[th]["over"] += p
                elif i + j < th:
                    uo[th]["under"] += p

    return vh, draw, va, uo


def _load_historical_seasons(cfg, n=ROLLING_WINDOWS):
    dfs = []
    for raw_name, clean_name in zip(cfg["historical_raw"], cfg["historical_clean"]):
        clean_path = os.path.join(cfg["data_dir"], clean_name)
        if os.path.exists(clean_path):
            dfs.append(pd.read_csv(clean_path))
        else:
            raw_df = pd.read_csv(os.path.join(cfg["data_dir"], raw_name))
            dfs.append(SA_functions.modify_DB(raw_df, n, 38))
    return pd.concat(dfs, ignore_index=True)


def _predict_df(df_target, model_home, model_away, training_cols):
    X_num = df_target[SA_functions.features]
    X_team = pd.get_dummies(
        df_target[["HomeTeam", "AwayTeam"]],
        columns=["HomeTeam", "AwayTeam"],
        drop_first=True,
    )
    X_final = pd.concat([X_num, X_team], axis=1).reindex(columns=training_cols, fill_value=0)
    xgh = np.maximum(0, model_home.predict(X_final))
    xga = np.maximum(0, model_away.predict(X_final))
    return xgh, xga


def evaluate_current_season(start_giornata=4, walk_forward=True, league="SA"):
    """
    Valuta l'accuratezza del modello sulla stagione corrente (2026/27).

    - walk_forward=True (consigliato): per ogni giornata g riallena il modello
      solo sulle stagioni storiche + giornate < g (nessun data leakage).
    - walk_forward=False: usa i modelli gia salvati in 01-Football/Models/.
    """
    cfg = get_league_config(league)
    df_curr_raw = pd.read_csv(os.path.join(cfg["data_dir"], cfg["current_stats"]))
    df_curr = SA_functions.modify_DB(df_curr_raw, ROLLING_WINDOWS, 38)
    max_giornata = int(df_curr["giornata"].max())

    if walk_forward:
        df_hist = _load_historical_seasons(cfg, ROLLING_WINDOWS)
    else:
        training_cols = joblib.load(cfg["cols_file"])
        model_home = XGBRegressor()
        model_away = XGBRegressor()
        model_home.load_model(cfg["model_home"])
        model_away.load_model(cfg["model_away"])

    records = []
    for g in range(start_giornata, max_giornata + 1):
        df_test = df_curr[df_curr["giornata"] == g].copy()
        if df_test.empty:
            continue

        if walk_forward:
            df_train = pd.concat([df_hist, df_curr[df_curr["giornata"] < g]], ignore_index=True)
            model_home, model_away, training_cols = SA_functions.train(df_train)

        xgh_arr, xga_arr = _predict_df(df_test, model_home, model_away, training_cols)

        for (_, row), xgh, xga in zip(df_test.iterrows(), xgh_arr, xga_arr):
            p_h, p_d, p_a, uo = _poisson_probs(float(xgh), float(xga))
            pred_1x2 = max([("H", p_h), ("D", p_d), ("A", p_a)], key=lambda x: x[1])[0]
            actual_1x2 = row["FTR"]
            actual_total = int(row["FTHG"]) + int(row["FTAG"])

            rec = {
                "giornata": int(g),
                "HomeTeam": row["HomeTeam"],
                "AwayTeam": row["AwayTeam"],
                "FTHG": int(row["FTHG"]),
                "FTAG": int(row["FTAG"]),
                "xGH": float(xgh),
                "xGA": float(xga),
                "actual_1x2": actual_1x2,
                "pred_1x2": pred_1x2,
                "correct_1x2": pred_1x2 == actual_1x2,
                "p_H": p_h,
                "p_D": p_d,
                "p_A": p_a,
            }
            for th in UNDER_OVER_THRESHOLDS:
                pred_over = uo[th]["over"] >= 0.5
                actual_over = actual_total > th
                rec[f"correct_uo_{th}"] = pred_over == actual_over
            records.append(rec)

    res = pd.DataFrame(records)
    mode_label = "WALK-FORWARD (senza data leakage)" if walk_forward else "MODELLI SALVATI"
    print(f"\n=== TEST ACCURATEZZA {cfg['name'].upper()} 2026/27 ({mode_label}) ===")
    print(f"Giornate valutate: {start_giornata} -> {max_giornata} ({len(res)} partite)\n")

    acc_1x2 = res["correct_1x2"].mean() * 100
    mae_h = np.mean(np.abs(res["xGH"] - res["FTHG"]))
    mae_a = np.mean(np.abs(res["xGA"] - res["FTAG"]))
    rmse_h = np.sqrt(np.mean((res["xGH"] - res["FTHG"]) ** 2))
    rmse_a = np.sqrt(np.mean((res["xGA"] - res["FTAG"]) ** 2))

    # Log-loss 1X2
    eps = 1e-15
    true_probs = [
        np.clip(r[f"p_{r['actual_1x2']}"], eps, 1 - eps) for _, r in res.iterrows()
    ]
    log_loss_1x2 = -float(np.mean(np.log(true_probs)))

    print(f"Accuratezza 1X2 : {acc_1x2:.2f}% ({res['correct_1x2'].sum()}/{len(res)})")
    print(f"Log-Loss 1X2    : {log_loss_1x2:.4f}")
    print(f"Gol Casa  (xGH) : MAE = {mae_h:.3f} | RMSE = {rmse_h:.3f}")
    print(f"Gol Trasf (xGA) : MAE = {mae_a:.3f} | RMSE = {rmse_a:.3f}")

    print("\n--- Accuratezza Under/Over ---")
    for th in UNDER_OVER_THRESHOLDS:
        col = f"correct_uo_{th}"
        print(f"  U/O {th:<3}: {res[col].mean() * 100:6.2f}% ({res[col].sum()}/{len(res)})")

    print("\n--- Dettaglio per classe 1X2 ---")
    for cls in ["H", "D", "A"]:
        sub = res[res["actual_1x2"] == cls]
        if len(sub) > 0:
            print(f"  Reale {cls}: {sub['correct_1x2'].mean() * 100:6.2f}% ({sub['correct_1x2'].sum()}/{len(sub)})")

    print("\n--- Accuratezza 1X2 per giornata ---")
    for g, grp in res.groupby("giornata"):
        print(f"  Giornata {g:>2}: {grp['correct_1x2'].mean() * 100:6.2f}% ({grp['correct_1x2'].sum()}/{len(grp)})")

    return res


if __name__ == "__main__":
    evaluate_current_season(start_giornata=4, walk_forward=True, league="SA")

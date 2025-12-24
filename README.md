##  Project Overview

This repository contains two independent academic case studies focused on sports outcome modeling:

- **Football (Serie A)**: prediction of match outcomes and expected goals using match statistics and rolling performance indicators.
- **Formula 1**: estimation of race performance and probability of victory based on grid position and historical driver performance.

Both case studies share a common academic goal:
- applying machine learning models to real-world sports data
- comparing probabilistic predictions with established analytical approaches
- evaluating model assumptions and limitations

The projects are developed with an emphasis on clarity, reproducibility, and scientific methodology rather than real-world deployment.

Each folder represents a standalone academic experiment and should be interpreted as a didactic example rather than a production-ready system.

## 🏎️ F1 Performance Predictor

This model utilizes an **XGBClassifier** to predict Formula 1 Grand Prix results. It focuses on the correlation between grid position, recent driver/team form, and historical track performance.

### Feature Description
The features are engineered to capture three fundamental pillars of racing:

#### 1. Qualifying Performance
* **`grid`**: The starting position on the grid. Statistically, this is the strongest predictor for the final race result.

#### 2. Driver Form (Rolling Averages)
* **`total_points`**: Total points accumulated by the driver in the current season.
* **`points_mean_3`**: Average points scored over the last 3 races.
* **`pos_mean_3`**: Average finishing position over the last 3 races.
* **`poschg_mean_3`**: Average position change (Finish - Grid) over the last 3 races. Indicates short-term recovery capability.
* **`poschg_mean_15`**: Average position change over the last 15 races. Indicates long-term proficiency in overtaking and race management.

#### 3. Track History
* **`avg_points_past_track`**: Average points scored by the driver on this circuit in previous seasons.
* **`avg_pos_past_track`**: Average finishing position on this circuit in past editions.

#### 4. Team Performance (Constructor Form)
* **`total_points_team`**: Total points scored by the constructor in the current championship.
* **`team_points_mean_3`**: Combined average points of both team drivers over the last 3 races.
* **`team_pos_mean_3`**: Average finishing position of both team drivers over the last 3 races.

---

## ⚽ Football Match Predictor

This model is designed to predict football match outcomes (1X2). The dataset is built on historical statistics and technical performance indicators for both **Home** and **Away** teams.

### Feature Structure
Features are organized across three time horizons: **3, 5, and 10 matches**.

#### 1. General Information and Standings
* **`giornata`**: The current matchday/round of the league.
* **`HP` / `AP`**: Total league points (Home / Away) accumulated up to the previous matchday.
* **`PCH` / `PCA`**: League standings position up to the previous matchday.
* **`MH` / `MA`**: Classification half (Top/Bottom half) where the team is currently located.

#### 2. Performance and Results (Rolling Stats)
Analyzes points and goals over the last **N** matches (3, 5, 10):
* **`PL[N]MH/A`**: Points obtained in the last N matches.
* **`GF[N]MH/A`**: Goals scored in the last N matches (Goals For).
* **`GS[N]MH/A`**: Goals conceded in the last N matches (Goals Suffered).

#### 3. Technical Stats and Shooting
Advanced indicators of offensive production and defensive solidity:
* **`TF[N]MH/A`**: Average total shots taken.
* **`TS[N]MH/A`**: Average total shots conceded.
* **`TFP[N]MH/A`**: Average shots on target taken.
* **`TSP[N]MH/A`**: Average shots on target conceded.

---

## 🛠️ Methodology & Data Integrity

### Data Leakage Prevention
> **Important:** All rolling statistics and standings-based features are calculated in **lagged mode**. This means they only include data available *before* the start of the event being predicted, ensuring the model's validity in real-world scenarios.

### Time-Window Analysis
The models use multiple time windows (3, 5, and 10 matches/races) to balance:
* **Short-term Form:** Capturing immediate physical and mental momentum.
* **Long-term Class:** Determining the structural technical value of the driver or squad.

---

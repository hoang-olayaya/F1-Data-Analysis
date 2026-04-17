# 🏎️ Project Specification: F1 World Championship Predictive Analytics

## 1. Project Overview
This project applies end-to-end Data Science methodologies to historical Formula 1 data. The ultimate goal is to transition from race-level descriptive analytics to season-level predictive modeling, accurately forecasting the probability of a driver winning the World Championship in a given season (specifically testing on the 2023 season).

## 2. Core Objectives
* **Data Wrangling:** Effectively merge and clean relational datasets, handling domain-specific missing values (e.g., `\N` for retirements).
* **Feature Engineering:** Transform granular race-by-race data into aggregated, season-level profiles (calculating total points, total wins, podiums, average grid position, etc.).
* **Predictive Modeling:** Build machine learning models to predict a binary target (`is_champion`).
* **Handling Imbalance:** Address the extreme class imbalance (only 1 champion per year) using techniques like `class_weight` and `scale_pos_weight`.
* **Explainable AI (XAI):** Extract and visualize Feature Importances to determine the most critical factors for winning a championship.

## 3. Data Architecture (Kaggle F1 Dataset)
We are utilizing 4 primary tables. The focus is on the modern era of F1 (Years: 1990 - Present).
* `results.csv`: Contains race outcomes, points, grid position, and finishing position.
* `races.csv`: Contains race metadata (year, race name).
* `drivers.csv`: Contains driver metadata (driverId, name, date of birth).
* `constructors.csv`: Contains team metadata (constructorId, team name).

## 4. Execution Pipeline (The 5 Phases)

### Phase 1: Preprocessing & Merging
* **Action:** Merge the 4 tables using `raceId`, `driverId`, and `constructorId`.
* **Cleaning:** Replace `\N` with `NaN` or `0` where appropriate. Filter the dataset to include only records where `year >= 1990`.

### Phase 2: Exploratory Data Analysis (EDA)
* **Visual 1:** Scatter plot with a regression line evaluating the correlation between Starting Grid (`grid`) and Finishing Position (`positionOrder`). Axes should be inverted.
* **Visual 2:** Horizontal Bar Chart of the Top 5 Constructors with the most podium finishes (Top 3) since 1990.

### Phase 3: Advanced Feature Engineering
* **Action:** Group data by `year` and `driverId` to create a `season_features` dataset.
* **Aggregated Features:** `total_points`, `wins`, `podiums`, `avg_grid`.
* **Derived Features:** `age` (current year - birth year) and `experience` (cumulative seasons raced).
* **Target Variable:** `is_champion` (1 for the driver with the highest `total_points` in that year, 0 for the rest).

### Phase 4: Modeling & Hyperparameter Tuning
* **Data Split:** Training Set (1990 - 2022) | Testing Set (2023).
* **Models to Train:**
  1. Logistic Regression (Baseline, `class_weight='balanced'`)
  2. XGBoost Classifier (`scale_pos_weight` optimized)
  3. Random Forest Classifier (Optimized via `GridSearchCV` and `StratifiedKFold`)
* **Output:** Use `predict_proba()` to get the probability of winning (%), rather than strict 0/1 classifications.

### Phase 5: Evaluation & Insights
* **Action:** Compare the predicted probabilities of the 3 models for the 2023 season and create an ensemble average probability.
* **Insight:** Extract `feature_importances_` from the best Random Forest model. Plot a professional bar chart sorting the features to answer: *What is the most decisive factor for winning an F1 Championship?*

## 5. Technology Stack
* `pandas`, `numpy` (Data manipulation)
* `matplotlib`, `seaborn` (Visualization)
* `scikit-learn`, `xgboost` (Machine Learning pipelines & algorithms)

## 6. How to Run the Project

### Prerequisites
1. Ensure you have **Python 3.10+** installed.
2. It is highly recommended to use a Virtual Environment (`.venv`).
3. Install the required libraries by running:
   ```bash
   pip install pandas numpy scikit-learn xgboost matplotlib seaborn
4. Data Setup: Ensure that the 4 raw Kaggle CSV files (results.csv, races.csv, drivers.csv, constructors.csv) are placed in the root directory of this project.
5. Execution
  You can run this project in two ways:
    Method 1: The Automated Way (Recommended): Run the master script to execute the entire end-to-end pipeline automatically.

      python run_all.py

    Method 2: The Step-by-Step Way: If you want to inspect the output of each phase individually, run the scripts in this exact sequence:

      python phase1_phase2.py
      python phase3_feature_engineering.py
      python phase4_modeling.py
      ython phase5_evaluation_insights.py

6. Expected Output
Upon successful execution, the pipeline will generate:
  season_features.csv: The aggregated dataset used for training.
  predictions_2023.csv: The raw probability scores for the 2023 championship.
  outputs/: A directory containing professional .png visualizations (EDA plots, top 2023 predictions, and Feature Importances).

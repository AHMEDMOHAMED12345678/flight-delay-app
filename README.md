# Smart Aviation & Flight Delay Prediction System

End-to-end machine learning system (regression, classification, clustering) that predicts, **before departure**, whether a US domestic flight will arrive 15+ minutes late, by how many minutes, and which flight profile it belongs to. Built for the Advanced Machine Learning project, Benha National University.

**Live demo:** https://flight-delay-app-9zb358c6qgfhcmh4azl2me.streamlit.app/

## Team

| Name | Section | Student ID |
|------|---------|-----------|
| احمد محمد احمد علي | 3 | 23030018 |
| عمار ياسر حسين | 3 | 23030244 |
| يوسف عبداللطيف يوسف | 1 | 23030229 |
| مارك أيمن | 1 | 23030260 |
| مايكل مدحت | 1 | 23030150 |
| يوسف احمد السيد | | 23030217 |
| روان محمد توفيق | | 23030072 |
| عمرو عماد زكريا | | |

## Problem and data

- **Users:** airline operations teams, airport planners, travelers.
- **Dataset:** *2015 Flight Delays and Cancellations* (US Department of Transportation, Bureau of Transportation Statistics, distributed on Kaggle). Files: `flights.csv` (5,819,079 rows, 31 columns), `airlines.csv`, `airports.csv`. The raw files are not stored in this repository because of their size; download them from Kaggle.
- **Modeling sample:** about 5% of the flights (288,415 rows), reduced to 259,105 rows after cleaning (cancelled/diverted flights and invalid airport codes removed).
- **Targets**
  - Regression: `ARRIVAL_DELAY` (minutes)
  - Classification: `IS_DELAYED` (arrival delay >= 15 minutes)
  - Clustering: flight profiles, no target used as input
- **Prediction time:** before departure. Only scheduled information is used (airline, airports, date, scheduled departure and duration, distance). All post-departure columns (departure delay, taxi times, wheels off/on, delay causes, etc.) are excluded to prevent target leakage.

## Methods (summary)

- **Preprocessing:** missing-value audit, invalid-record removal, feature engineering (hour of day as sin/cos, weekend, season, haul length, scheduled speed, airport coordinates), `Pipeline` + `ColumnTransformer` fitted on training data only, one-hot encoding with unknown-category handling, standardization for linear models.
- **Experiments:** E01 missing values, E02 outliers, E03 scaling, E04 encoding and features, E05 PCA, E06 tuning, E07 decision tree vs AdaBoost, E08 K-Means random vs K-Means++, E09 K-Means++ vs hierarchical clustering.
- **Models:** Linear Regression, Logistic Regression, Decision Tree (classifier and regressor), AdaBoost (classifier and regressor), K-Means++, hierarchical clustering. **Advanced extension:** Random Forest and LightGBM.
- **Evaluation:** independent test set, 5-fold cross-validation for model selection and tuning, models selected on validation results (not on the test set).

## Results (independent test set)

| Task | Best model | Result |
|------|-----------|--------|
| Classification (threshold 0.20) | LightGBM (tuned) | ROC-AUC 0.722, F1 0.434, recall 0.633, precision 0.331 |
| Regression | LightGBM (tuned) | MAE 19.80 min, RMSE 37.64 min, R² 0.092 |
| Clustering | K-Means++ (k = 3) | silhouette about 0.18 (weak separation) |

## Optional challenges (bonus)

1. **Explainable AI (SHAP):** SHAP values of the tuned LightGBM classifier on 2,000 test flights (global importance, beeswarm, and a waterfall for one high-risk flight). Shown in the **Explainability** tab and generated in the notebook. The most influential features are the day of the year and the scheduled departure time.
2. **Dynamic decision threshold:** the **Threshold analysis** tab lets the user move the threshold and see precision, recall, F1, specificity, accuracy, the confusion matrix and the threshold curves, computed on 20,000 labeled flights of the independent test set, for any of the classifiers.
3. **Cloud deployment:** the app is hosted for free on Streamlit Community Cloud, linked to this repository (see *Deployment*).

## Limitations

- One year of data (2015) and a random split rather than a time-aware split. The most important feature is the day of the year, which partly encodes specific 2015 events (storms, holidays) and will not transfer to other years.
- No weather or air-traffic information is available before departure, so the delay in minutes is hard to predict (low R²). The classifier is best used to rank flights by delay risk.
- Hierarchical clustering cannot assign new records to clusters, so the app uses K-Means for new flights.
- Probability scales differ between models (for example AdaBoost outputs a narrow range), so the decision threshold should be adjusted when switching models.
- The threshold analysis uses a 20,000-flight sample of the test set.

## Repository structure

```
flight-delay-app/
├── app.py              Streamlit application (8 tabs)
├── core.py             input validation, feature engineering, prediction
├── requirements.txt    pinned dependencies
├── artifacts/          saved pipelines/models (.joblib), config.json, evaluation tables
├── app_data/           EDA sample, lookup tables, cluster profiles, sample CSV inputs,
│                       threshold evaluation data, SHAP charts
└── notebook/           analysis notebook (project.ipynb)
```

## Installation

Requires a recent Python 3 (the pinned versions need a modern Python).

```bash
git clone https://github.com/AHMEDMOHAMED12345678/flight-delay-app.git
cd flight-delay-app
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS
pip install -r requirements.txt
```

## Launch the application

```bash
streamlit run app.py
```

Open http://localhost:8501. The app loads the saved pipelines and models from `artifacts/`; **no retraining and no database are needed**.

### Application features

- **Overview:** project description, dataset statistics, cleaning log.
- **Data exploration:** interactive charts and summary statistics.
- **Predict one flight:** manual entry of a record; delay probability, label, expected delay in minutes, and cluster.
- **Batch prediction (CSV):** upload a CSV (any column order), view and download predictions. Invalid rows are rejected with the reason; missing values are imputed and unknown categories are handled automatically.
- **Clusters:** cluster profiles and visualization.
- **Model comparison:** test and cross-validation results.
- **Threshold analysis:** interactive decision threshold with precision, recall, F1, specificity, accuracy and the confusion matrix on labeled test data.
- **Explainability:** SHAP charts of the best classifier.
- **Sidebar:** choose the classification model, the regression model, and the decision threshold used for predictions.

### Sample inputs

- `app_data/sample_input.csv`: 300 valid records.
- `app_data/sample_input_messy.csv`: reordered columns, missing values, unknown airline/airport, and invalid values (month 13, negative and extreme distance). Expected result: 297 predicted, 3 rejected.

Required columns: `AIRLINE, ORIGIN_AIRPORT, DESTINATION_AIRPORT, MONTH, DAY, DAY_OF_WEEK, SCHEDULED_DEPARTURE (hhmm), SCHEDULED_TIME (min), DISTANCE (miles)`.

## Reproducing the training

The analysis notebook (data loading, audit, cleaning, EDA, experiments E01-E09, model training, SHAP, threshold data, and export of the artifacts) is in `notebook/project.ipynb`. It reads the flights data from a SQL Server database (`flights_db`) that it fills once from the three Kaggle CSV files. To run it without SQL Server, replace the loading cells with `pd.read_csv` on `flights.csv` and sample about 5% of the rows with a fixed seed (`random_state=42`). Set `APP_DIR` in the settings cell to the path of the application folder so that the models and data are saved there. All random seeds are fixed to 42. A full run takes about one hour.

## Deployment

The app is deployed on Streamlit Community Cloud (free): the GitHub repository is connected at https://share.streamlit.io, branch `main`, main file `app.py`, with the Python version selected in the advanced settings. Pushing to `main` redeploys the app automatically. The free tier puts an idle app to sleep, so the first request after a pause can be slow.

# San Diego Wildfire Predictor

An XGBoost-based machine learning program that predicts where a San Diego County wildfire will spread **the next day**. It treats the area around a fire as a grid of pixels, pulls in interpolated weather from nearby stations plus fire-history features, and estimates the probability that each pixel burns within the next 24 hours, producing a day-by-day pixel map.

## How It Works

1. **Load data.** Daily fire perimeters for San Diego (GeoPackage), weather station locations, and daily weather observations.
2. **Build pixel training data.** For each fire and each consecutive pair of days (day *n* → day *n+1*), a grid of candidate points is laid over the 2 km buffer around the day-*n* perimeter at 250 m spacing, excluding pixels already inside the perimeter. Each point is labeled `burned = 1` if it falls inside the day-*n+1* perimeter, otherwise `0`.
3. **Attach weather.** Each pixel is converted to lat/lon and assigned temperature, humidity, wind speed, and wind direction (as u/v components) from the nearest weather stations using inverse distance weighting (IDW).
4. **Add fire-history features.** Previous-day growth, previous-day wind speed, and cumulative burned area before the predicted day.
5. **Check data quality.** Row counts, missing values, duplicate pixels, and class balance are reported before training.
6. **Train and evaluate.** An XGBoost classifier is cross-validated with `GroupKFold` (grouped by fire, so no fire appears in both the train and test splits) and compared against a distance-only baseline, then retrained on all data for the final model.
7. **Inspect feature importance** to see which factors drive predicted spread.
8. **Render a pixel map** of out-of-fold predicted probabilities for an example fire-day, with the current and actual next-day perimeters outlined.

## Features Used

| Feature | Description |
|---|---|
| `dist_to_current_perim` | Distance (m) from the pixel to the current fire perimeter |
| `temp` | IDW-interpolated temperature from nearby stations |
| `humidity` | IDW-interpolated relative humidity |
| `wind_speed` | IDW-interpolated wind speed |
| `wind_u`, `wind_v` | East-west and north-south wind components |
| `prev_day_growth` | Area (km²) the fire grew on the previous day |
| `prev_day_wind_speed` | Wind speed on the previous day |
| `total_area_currently` | Cumulative area burned before the predicted day |

## Model

- **Algorithm:** `xgboost.XGBClassifier`
- **Hyperparameters:** `n_estimators=300`, `max_depth=6`, `learning_rate=0.05`, `random_state=1`
- **Class imbalance:** most pixels do not burn, so `scale_pos_weight` is set to the negative/positive ratio of the training labels in each fold
- **Validation:** 5-fold `GroupKFold` by `fire_id`, reporting ROC AUC, PR AUC, a classification report per fold, and a distance-only baseline for comparison

## Project Structure

```
San_Diego_Wildfire_Predictor/
├── main.py            # Entry point: runs the full pipeline end to end
├── data_prep.py       # Candidate pixel generation, labeling, fire-history features, data checks
├── model.py           # XGBoost training, cross-validation, and feature importance
├── weather.py         # Weather station KD-tree and IDW interpolation helpers
├── maps.py            # Predicted probability map for a fire-day
├── requirements.txt   # Python dependencies
└── California_Historic_Fire_Perimeters_*.csv   # Historic California fire perimeter data
```

## Requirements

- Python 3.9+
- `pandas`
- `numpy`
- `geopandas`
- `shapely` (2.0 or newer)
- `scikit-learn`
- `xgboost`
- `scipy` (for the station KD-tree)
- `matplotlib`

```bash
pip install -r requirements.txt
```

## Data

The pipeline expects three input files:

| File | Contents |
|---|---|
| `filtered_san_diego_daily.gpkg` | Daily fire perimeter polygons for San Diego fires. Needs columns `id_left` (fire ID), `event_day`, `date`, `dy_ar_km2` (daily area growth in km²), and geometry, in **EPSG:32611** (UTM zone 11N). |
| `weather_stations.csv` | Station IDs and coordinates. |
| `weather_data.csv` | Daily observations per station: `temp`, `humidity`, `wind_speed`, and wind direction. |

The repository includes the **California Historic Fire Perimeters** dataset (CAL FIRE), which is the source for building the daily San Diego perimeter file.

## Usage

Run the pipeline, pointing it at your data files:

```bash
python main.py --fires data/filtered_san_diego_daily.gpkg \
               --stations data/weather_stations.csv \
               --weather data/weather_data.csv
```

Optional arguments: `--fire-id-col` (default `id_left`), `--out-dir` (default `outputs`), and `--n-splits` (default `5`).

This builds the training set, prints a data quality report, prints per-fold metrics, trains the final model, and saves the following to the output folder:

| File | Contents |
|---|---|
| `fold_scores.csv` | ROC AUC for each cross-validation fold |
| `feature_importance.csv` | Feature importance from the final model |
| `wildfire_model.json` | The trained XGBoost model |
| `example_map.png` | Predicted next-day spread map for an example fire-day |

## Results

| Metric | Model | Distance-only baseline |
|---|---|---|
| Mean ROC AUC (5-fold, grouped by fire) | _TBD_ | _TBD_ |
| Mean PR AUC (5-fold, grouped by fire) | _TBD_ | _TBD_ |

Top features: _TBD_

![Example prediction map](outputs/example_map.png)

## Roadmap

- Add terrain features (altitude/elevation, slope, aspect)
- Add nearby fuel and vegetation data

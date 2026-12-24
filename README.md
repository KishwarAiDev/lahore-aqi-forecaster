# Lahore Smog Forecaster

A PyTorch neural network that forecasts tomorrow's US AQI (air quality index) for Lahore from today's air quality readings. Every experiment is tracked with MLflow and the settings are tuned with Optuna. A Streamlit app turns the forecast into an AQI category with simple health advice.

**Live app:** (https://aqi-forcaster.streamlit.app/)

## Problem

Smog is a serious health problem in Lahore, especially from November to January. People need to know in advance whether the air will be harmful. This project forecasts the next day's US AQI so that the forecast can be turned into a category (for example Unhealthy or Very Unhealthy) and advice.

## Data

"Air Quality Dataset for Lahore" by Nitiraj Kulkarni (Zenodo, CC0): https://zenodo.org/records/18673725

- Daily values from 2022-08-01 to 2026-02-18 (1,298 days, no missing days).
- Pollutants (PM2.5, PM10, carbon monoxide, nitrogen dioxide, sulphur dioxide, ozone, aerosol optical depth, dust, UV index) and the US AQI.
- The values come from the Open-Meteo Air Quality service (CAMS global model). They are model estimates, not measurements from sensors on the ground.

## Method

1. **Target:** tomorrow's US AQI.
2. **Features (16):** today's pollutant readings and AQI, the AQI of the last two days, the 7-day average of AQI and PM2.5, and the month (as sine and cosine so that December is close to January). All features use only today and the past.
3. **Split by time, not randomly**, to avoid data leakage:
   - Train: 900 days (2022-08-11 to 2025-01-26)
   - Validation: 193 days (2025-01-27 to 2025-08-07)
   - Test: 194 days (2025-08-08 to 2026-02-17), used only once at the end
4. **Baselines:** "tomorrow = today", "tomorrow = 7-day average" and Ridge regression.
5. **Model:** a small MLP (two hidden layers) in PyTorch, trained with Adam and early stopping.
6. **Tuning:** Optuna with 30 trials over layer sizes, dropout, learning rate, weight decay and batch size. Best validation MAE: 12.21.
7. **Tracking:** every baseline, every Optuna trial and the final model are logged in MLflow (parameters, metrics, loss curves and model files).
8. **Deployment:** the trained weights are exported as plain numbers (`model_weights.npz`) so that the web app runs with numpy only and does not need PyTorch. The exported weights give the same predictions as PyTorch (maximum difference 0.00002).

## Results

Validation set (used for choosing and tuning the model):

| Model | MAE |
|---|---|
| Tomorrow = today | 20.2 |
| Ridge regression | 14.4 |
| MLP, default settings | 12.7 |
| MLP, tuned with Optuna | 12.2 |

Test set (194 days, evaluated once):

| Model | MAE | RMSE |
|---|---|---|
| **Neural network (PyTorch)** | **8.6** | **11.3** |
| Ridge regression | 11.7 | 14.8 |
| Tomorrow = today | 14.8 | 19.8 |

The network picked the correct AQI category on 84% of test days, and the correct category or one category off on 100% of test days.

## Dashboard

The Streamlit app has two modes: pick a date from the test period and compare the forecast with what actually happened, or enter your own readings. It also shows the model's test results and a forecast-versus-actual chart.

## How to run

```
pip install -r requirements-train.txt
python baseline.py        # simple baselines
python train_mlp.py       # first neural network, logged in MLflow
python tune.py            # Optuna tuning (30 trials)
python final_test.py      # final test evaluation and weight export
mlflow ui --backend-store-uri sqlite:///mlflow.db   # open http://127.0.0.1:5000
python -m streamlit run app.py
```

The web app itself only needs `requirements.txt` (no PyTorch).

## Project structure

- `data/air_quality_historical.csv`: the dataset
- `data_prep.py`: feature building and the time-based split
- `explore.py`: first look at the data
- `baseline.py`: baseline models
- `mlp_core.py`: the neural network and the training loop
- `train_mlp.py`: first run with default settings
- `tune.py`: Optuna tuning
- `final_test.py`: final test evaluation and export of the weights
- `app.py`: Streamlit dashboard
- `mlflow.db` and `mlruns/`: all tracked experiments
- `model_weights.npz`, `results.json`, `features.json`, `best_params.json`: results of training

## Limitations

- The air quality values are model estimates (CAMS via Open-Meteo), not ground sensor readings.
- The app works on historical data. It is not connected to live data.
- The model learned from only about 900 days, so it can be wrong, especially on sudden changes.
- The test set covers August to February only (it includes November, December and January). March to July were part of the validation set, so no final test result is reported for them.
- The test period has 194 days from one season, so the results may be different in other periods.
- Weather (wind, rain, temperature) is not used as a feature, although it strongly affects air quality. Adding weather is the most useful next step.
- Forecasts are for one day ahead only. Health advice is general guidance, not medical advice.
- Results can differ slightly with other library versions or machines.

## Credits

Data: Nitiraj Kulkarni, "Air Quality Dataset for Lahore" (Zenodo, CC0). Air quality values from Open-Meteo (CAMS global); city information from GeoNames.
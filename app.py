import json

import numpy as np
import pandas as pd
import streamlit as st

from data_prep import load_splits

st.set_page_config(page_title="Lahore Smog Forecaster", page_icon="🌫️", layout="wide")

# Category name, message type and advice for each AQI range
LEVELS = [
    (50, "Good", "success",
     "Air quality is good. Normal outdoor activities are fine."),
    (100, "Moderate", "info",
     "Air quality is acceptable. Unusually sensitive people should take it easy outdoors."),
    (150, "Unhealthy for Sensitive Groups", "warning",
     "Children, older adults and people with asthma or heart disease should limit long outdoor activity."),
    (200, "Unhealthy", "error",
     "Everyone should reduce long outdoor activity. Wear a mask outdoors and keep windows closed."),
    (300, "Very Unhealthy", "error",
     "Avoid outdoor activity. Wear an N95 mask if you must go out."),
    (10_000, "Hazardous", "error",
     "Stay indoors. Wear an N95 mask if you must go out, and seek medical help if you have trouble breathing."),
]
MONTHS = ["January", "February", "March", "April", "May", "June",
          "July", "August", "September", "October", "November", "December"]
POLLUTANTS = {
    "pm2_5": "PM2.5 today",
    "pm10": "PM10 today",
    "carbon_monoxide": "Carbon monoxide",
    "nitrogen_dioxide": "Nitrogen dioxide",
    "sulphur_dioxide": "Sulphur dioxide",
    "ozone": "Ozone",
    "aerosol_optical_depth": "Aerosol optical depth",
    "dust": "Dust",
    "uv_index": "UV index",
}


def describe(aqi):
    for upper, name, kind, advice in LEVELS:
        if aqi <= upper:
            return name, kind, advice


# ---------------------------------------------------------------
# Load the model (plain numbers, so PyTorch is not needed here)
# ---------------------------------------------------------------
@st.cache_resource
def load_model():
    w = np.load("model_weights.npz")
    return {k: w[k] for k in w.files}


@st.cache_data
def load_data():
    train, val, test, features = load_splits()
    full = pd.concat([train, val, test]).reset_index(drop=True)
    with open("results.json") as f:
        results = json.load(f)
    return full, features, len(train) + len(val), results


W = load_model()
full, features, test_start, results = load_data()
test_df = full.iloc[test_start:].reset_index(drop=True)


def predict(X):
    """The same neural network as in PyTorch, written with plain numpy."""
    x = (np.asarray(X, dtype=float) - W["x_mean"]) / W["x_scale"]
    h = np.maximum(x @ W["w0"].T + W["b0"], 0)
    h = np.maximum(h @ W["w1"].T + W["b1"], 0)
    out = (h @ W["w2"].T + W["b2"]).ravel()
    return out * float(W["y_std"]) + float(W["y_mean"])


# ---------------------------------------------------------------
# Header
# ---------------------------------------------------------------
st.title("🌫️ Lahore Smog Forecaster")
st.caption(
    "Forecasts tomorrow's US AQI for Lahore from today's air quality, using a small "
    "neural network (PyTorch). This is a demo on historical data, not a live service."
)

mode = st.radio(
    "How do you want to use it?",
    ["Pick a date (demo)", "Enter readings myself"],
    horizontal=True,
)

left, right = st.columns(2)
actual_tomorrow = None
chart_data = None

# ---------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------
with left:
    if mode == "Pick a date (demo)":
        st.subheader("Choose a day")
        d_min, d_max = test_df["date"].min().date(), test_df["date"].max().date()
        chosen = st.date_input("Today's date", value=d_max, min_value=d_min, max_value=d_max)
        st.caption(
            f"Only dates from {d_min} to {d_max} can be chosen. The model never saw these "
            "days during training, so the forecast is a fair test."
        )
        row = test_df[test_df["date"].dt.date == chosen].iloc[0]
        X_row = row[features].values.astype(float).reshape(1, -1)
        actual_tomorrow = float(row["target"])
        today_aqi = float(row["us_aqi"])
        month_number = int(chosen.month)
        window = full[(full["date"] <= pd.Timestamp(chosen))
                      & (full["date"] > pd.Timestamp(chosen) - pd.Timedelta(days=30))]
        chart_data = window.set_index("date")[["us_aqi"]].rename(columns={"us_aqi": "US AQI (last 30 days)"})
    else:
        st.subheader("Enter air quality readings")
        month_name = st.selectbox("Month", MONTHS, index=11)
        month_number = MONTHS.index(month_name) + 1
        monthly = full[full["date"].dt.month == month_number][features].mean()
        c1, c2 = st.columns(2)
        with c1:
            today_aqi = st.number_input("US AQI today", 0, 500, 160)
            aqi_lag1 = st.number_input("US AQI yesterday", 0, 500, 155)
        with c2:
            aqi_lag2 = st.number_input("US AQI two days ago", 0, 500, 150)
            aqi_mean7 = st.number_input("Average US AQI of the last 7 days", 0, 500, 155)
        values = {}
        with st.expander("Pollutant readings (optional, typical values for the month are used)"):
            for key, label in POLLUTANTS.items():
                values[key] = st.number_input(label, 0.0, 10000.0, round(float(monthly[key]), 2))
            values["pm25_mean7"] = st.number_input(
                "Average PM2.5 of the last 7 days", 0.0, 1000.0, round(float(monthly["pm25_mean7"]), 2)
            )
        values.update({
            "us_aqi": today_aqi, "aqi_lag1": aqi_lag1, "aqi_lag2": aqi_lag2, "aqi_mean7": aqi_mean7,
            "month_sin": np.sin(2 * np.pi * month_number / 12),
            "month_cos": np.cos(2 * np.pi * month_number / 12),
        })
        for key in features:
            values.setdefault(key, float(monthly[key]))
        X_row = np.array([[values[k] for k in features]], dtype=float)

# ---------------------------------------------------------------
# Forecast
# ---------------------------------------------------------------
with right:
    st.subheader("Forecast for tomorrow")
    forecast = float(predict(X_row)[0])
    name, kind, advice = describe(forecast)
    getattr(st, kind)(f"**{name}**: US AQI about {forecast:.0f}")
    st.write(advice)

    m1, m2, m3 = st.columns(3)
    m1.metric("Today's AQI", f"{today_aqi:.0f}")
    m2.metric("Forecast for tomorrow", f"{forecast:.0f}", f"{forecast - today_aqi:+.0f}")
    if actual_tomorrow is not None:
        m3.metric("Actual tomorrow", f"{actual_tomorrow:.0f}", f"error {forecast - actual_tomorrow:+.0f}",
                  delta_color="off")

    if month_number in (10, 11, 12, 1):
        st.warning("It is smog season in Lahore (October to January). AQI is often high and changes slowly.")
    if chart_data is not None:
        st.line_chart(chart_data)
    st.caption("General guidance only, not medical advice.")

# ---------------------------------------------------------------
# Model performance
# ---------------------------------------------------------------
st.divider()
st.header("How good is the model?")
st.caption(
    f"Tested on {results['test_days']} days ({results['test_period'][0]} to "
    f"{results['test_period'][1]}) that the model never saw during training or tuning."
)

p1, p2, p3 = st.columns(3)
nn_mae = results["mae_rmse"]["neural_network"][0]
p1.metric("Typical error (MAE)", f"{nn_mae} AQI points")
p2.metric("Correct AQI category", f"{results['category_accuracy']:.0%}")
p3.metric("Correct or one category off", f"{results['within_one_category']:.0%}")

table = pd.DataFrame(
    {
        "Model": ["Neural network (PyTorch)", "Ridge regression", "Tomorrow = today"],
        "MAE": [results["mae_rmse"][k][0] for k in ("neural_network", "ridge", "tomorrow_equals_today")],
        "RMSE": [results["mae_rmse"][k][1] for k in ("neural_network", "ridge", "tomorrow_equals_today")],
    }
)
st.dataframe(table, hide_index=True)

compare = pd.DataFrame(
    {
        "Actual tomorrow": test_df["target"].values,
        "Forecast": predict(test_df[features].values),
    },
    index=test_df["date"],
)
st.line_chart(compare)

with st.expander("Limitations"):
    st.write(
        "- The air quality values come from a model (Open-Meteo, CAMS), not from sensors on the ground.\n"
        "- The app works on historical data from August 2022 to February 2026. It is not connected to live data.\n"
        "- The model learned from only about 900 days, so it can be wrong, especially on sudden changes.\n"
        "- Forecasts are for one day ahead only."
    )
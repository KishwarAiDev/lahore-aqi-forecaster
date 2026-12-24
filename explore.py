import pandas as pd

# 1. Load the data (parse the date column as real dates)
df = pd.read_csv("data/air_quality_historical.csv", parse_dates=["date"])

# 2. Size and date range
print("Rows and columns:", df.shape)
print("Date range:", df["date"].min().date(), "to", df["date"].max().date())

# 3. First rows
print(df.head())

# 4. Missing values per column
print("\nMissing values per column:")
print(df.isna().sum())

# 5. Summary of the target (US AQI)
print("\nUS AQI summary:")
print(df["us_aqi"].describe().round(1))

# 6. Average US AQI for each month (shows the smog season)
df["month"] = df["date"].dt.month
print("\nAverage US AQI by month:")
print(df.groupby("month")["us_aqi"].mean().round(0))
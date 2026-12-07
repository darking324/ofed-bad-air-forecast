"""Core analysis for OfEd Brief 2 — next-day PM2.5 forecast, Delhi + Chennai.
Data: AkshayKarthick/india-weather-air-quality (Hugging Face), modelled
Open-Meteo/CAMS values, NOT CPCB station readings.
Train/test: chronological, last 20% as test. Target: next-day pm2_5_mean.
Features: yesterday pm2.5 + wind_speed_10m_max, temperature_2m_mean,
relative_humidity_2m_mean (all from the day the forecast is made)."""
import pandas as pd, numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

aq = pd.read_csv("data/air_quality_daily.csv", parse_dates=["date"])
w  = pd.read_csv("data/weather_daily.csv",  parse_dates=["date"])
df = aq.merge(w, on=["date","city"], how="inner")
df = df[["date","city","pm2_5_mean","wind_speed_10m_max",
         "temperature_2m_mean","relative_humidity_2m_mean"]].sort_values(["city","date"])
df.to_csv("data/joined_delhi_chennai_all.csv", index=False)

CITIES = ["Delhi", "Chennai"]
FEATS = ["pm2_5_yest","wind_speed_10m_max","temperature_2m_mean","relative_humidity_2m_mean"]
results = {}
for city in CITIES:
    d = df[df.city==city].copy()
    # Lag/target built on the FULL daily series first, so "tomorrow" is always
    # the next calendar day (no jump across the Dec-Sep gap between seasons).
    d["pm2_5_yest"] = d["pm2_5_mean"].shift(1)
    d["target"] = d["pm2_5_mean"].shift(-1)   # tomorrow's PM2.5
    d = d.dropna().reset_index(drop=True)
    # Oct + Nov only, all years (2022-2026); keep only rows whose target day
    # is also in Oct-Nov (no cross-season targets)
    d = d[d.date.dt.month.isin([10,11]) & d.date.add(pd.Timedelta(days=1)).dt.month.isin([10,11])].reset_index(drop=True)
    n_test = int(round(len(d)*0.20))
    train, test = d.iloc[:-n_test], d.iloc[-n_test:]
    base_pred = test["pm2_5_yest"]            # persistence: tomorrow = today
    base_mae = mean_absolute_error(test["target"], base_pred)
    ridge = Ridge(alpha=1.0).fit(train[FEATS], train["target"])
    rf = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1).fit(train[FEATS], train["target"])
    ridge_mae = mean_absolute_error(test["target"], ridge.predict(test[FEATS]))
    rf_mae = mean_absolute_error(test["target"], rf.predict(test[FEATS]))
    results[city] = dict(n=len(d), n_train=len(train), n_test=len(test),
        test_from=str(test.date.min().date()), test_to=str(test.date.max().date()),
        mean_pm25=round(d.pm2_5_mean.mean(),1), base_mae=round(base_mae,2),
        ridge_mae=round(ridge_mae,2), rf_mae=round(rf_mae,2),
        ridge_gain=round(100*(base_mae-ridge_mae)/base_mae,1),
        rf_gain=round(100*(base_mae-rf_mae)/base_mae,1),
        days_over_100=int((test["target"]>100).sum()))
    test_out = test[["date","pm2_5_mean","pm2_5_yest","target"]].copy()
    test_out["ridge_pred"] = ridge.predict(test[FEATS]).round(2)
    test_out["rf_pred"] = rf.predict(test[FEATS]).round(2)
    test_out.to_csv(f"data/test_predictions_{city.lower()}.csv", index=False)
    d.to_csv(f"data/oct_nov_{city.lower()}.csv", index=False)
    print(city, results[city])
import json
json.dump(results, open("results.json","w"), indent=2)
# correlation PM2.5 vs wind, Oct-Nov
for city in CITIES:
    d = df[(df.city==city) & (df.date.dt.month.isin([10,11]))]
    print(city, "corr pm2.5 vs wind:", round(d["pm2_5_mean"].corr(d["wind_speed_10m_max"]),3),
          "| mean wind:", round(d.wind_speed_10m_max.mean(),1),
          "| mean pm2.5 Oct-Nov:", round(d.pm2_5_mean.mean(),1),
          "| days pm2.5>100:", int((d.pm2_5_mean>100).sum()), "of", len(d))

import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
               "language_info": {"name": "python", "version": "3.12"}}

def md(s): return nbf.v4.new_markdown_cell(s.strip())
def code(s): return nbf.v4.new_code_cell(s.strip())

nb.cells = [
md("""# Warn a city a day ahead about bad air — and beat a simple guess

**OfEd Campus Program, Brief 2 (Machine Learning & Data Science) — Abhishek Kumar, B.Tech CSE (AI & ML), Sharda University**

**Question:** can a small model warn Delhi and Chennai one day before a bad-air day (next-day PM2.5 above 100 µg/m³), and can it beat the simple guess "tomorrow will be like today"?

**Data — read this first:** all PM2.5 and weather values come from the Hugging Face dataset **AkshayKarthick/india-weather-air-quality** (https://huggingface.co/datasets/AkshayKarthick/india-weather-air-quality). These are **modelled values from Open-Meteo (CAMS global model for air quality, ERA5/IFS for weather), NOT CPCB station readings**. So every number below is a forecast of what the model data says — it is not a measurement from a Delhi or Chennai monitoring station, and it must not be used for health or policy decisions. For official forecasts use CPCB / SAFAR / IITM.
"""),
md("""## Step 0 — Load the data and join on date + city"""),
code("""import pandas as pd, numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

aq = pd.read_csv("data/air_quality_daily.csv", parse_dates=["date"])
w  = pd.read_csv("data/weather_daily.csv",  parse_dates=["date"])
print("air quality:", aq.shape, "| weather:", w.shape)
print("air-quality columns used: pm2_5_mean")
print("weather columns used: wind_speed_10m_max, temperature_2m_mean, relative_humidity_2m_mean")

df = aq.merge(w, on=["date", "city"], how="inner")
df = df[["date", "city", "pm2_5_mean", "wind_speed_10m_max",
         "temperature_2m_mean", "relative_humidity_2m_mean"]].sort_values(["city", "date"])
print("joined rows:", len(df), "| dates:", df.date.min().date(), "->", df.date.max().date())
print("cities:", df.city.nunique())
df.head(3)"""),
md("""## Step 1 — What the Business Today report says (17 Nov 2026)

Delhi's AQI rose to 246 ("poor") on 17 Nov 2026 — the cleanest reading in 16 days, but the city had stayed "poor" or worse for 16 straight days. PM2.5 is the principal pollutant. Fog, 17 °C, 90% humidity and light winds of 3.7 km/h trapped pollutants near the surface. NCR cities were hit too (Gurugram 297, Noida Sector 62: 335). **Who is hurt most:** children, older adults, and people with asthma, heart disease or other chronic respiratory conditions. **What a one-day warning lets them do:** limit prolonged outdoor exertion the next day, avoid early-morning hours when pollution and fog coincide, and wear a well-fitted N95/N99 mask if they must go out.

Source: https://www.businesstoday.in/india/story/delhi-pollution-air-quality-turns-poor-again-as-aqi-rises-to-246-ncr-cities-remain-in-grip-of-smog-567745-2026-11-17
"""),
md("""## Step 2 — Daily PM2.5 next to wind speed, October–November (Delhi + Chennai)

October and November only, 2022–2026. Dashed line = PM2.5 of 100 µg/m³, the "bad-air day" threshold used in this brief. Delhi's PM2.5 sits far above Chennai's, and Delhi crosses 100 on 102 of 305 Oct–Nov days; Chennai never crosses 100 in this period. Wind and PM2.5 move in opposite directions in Delhi (correlation −0.41): calm air lets pollution build up, which matches the Business Today report's light winds of 3.7 km/h. In Chennai the link is weak (+0.15) — sea breeze dominates, and the one wind spike near 45 km/h is a real cyclone-period reading (Oct 2025), not an error.
"""),
code("""fig, axes = plt.subplots(2, 1, figsize=(12, 7))
for ax, city in zip(axes, ["Delhi", "Chennai"]):
    d = df[(df.city == city) & (df.date.dt.month.isin([10, 11]))].copy()
    x = np.arange(len(d))
    ax.plot(x, d.pm2_5_mean, color="#c0392b", lw=0.8)
    ax.axhline(100, color="#c0392b", ls="--", lw=0.8, alpha=0.6)
    ax.set_ylabel("PM2.5 (µg/m³)", color="#c0392b")
    ax.set_ylim(0, max(320, d.pm2_5_mean.max() * 1.05))
    ax2 = ax.twinx()
    ax2.plot(x, d.wind_speed_10m_max, color="#2471a3", lw=0.8)
    ax2.set_ylabel("Wind speed max (km/h)", color="#2471a3")
    ax2.set_ylim(0, 45)
    ax.set_title(f"{city} — daily PM2.5 vs max wind speed, October–November (2022–2026)")
    yrs = d.date.dt.year.values
    for i in range(1, len(d)):
        if yrs[i] != yrs[i-1]:
            ax.axvline(i - 0.5, color="grey", lw=0.7, ls=":")
    ticks = [i for i in range(0, len(d), 61)]
    ax.set_xticks(ticks)
    ax.set_xticklabels([d.date.iloc[i].strftime("%b %Y") for i in ticks], rotation=30)
    ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig("chart_pm25_wind.png", dpi=150)
plt.show()

for city in ["Delhi", "Chennai"]:
    d = df[(df.city == city) & (df.date.dt.month.isin([10, 11]))]
    print(f"{city}: Oct-Nov mean PM2.5 {d.pm2_5_mean.mean():.1f} µg/m³ | "
          f"days >100: {(d.pm2_5_mean > 100).sum()} of {len(d)} | "
          f"corr(PM2.5, wind) = {d.pm2_5_mean.corr(d.wind_speed_10m_max):.2f} | "
          f"mean wind {d.wind_speed_10m_max.mean():.1f} km/h")"""),
md("""## Step 3 — Baseline vs model: next-day PM2.5

- **Baseline (persistence):** tomorrow's PM2.5 = today's PM2.5.
- **Model:** Ridge regression. Target = next-day PM2.5. Features, all known on the day the forecast is made: yesterday's PM2.5, max wind speed, mean temperature, mean relative humidity. (A RandomForest was also tried for comparison.)
- **Same setup for both cities:** October–November data, 2022–2026 (300 usable days each after building the lag/target on the full daily series, so "tomorrow" is always the next calendar day). **Time split: last 20% as test** — the test set is Oct–Nov 2026 (60 days); training is Oct–Nov 2022–2025 (240 days). Metric: mean absolute error (MAE) in µg/m³.
"""),
code("""FEATS = ["pm2_5_yest", "wind_speed_10m_max", "temperature_2m_mean", "relative_humidity_2m_mean"]
rows = []
for city in ["Delhi", "Chennai"]:
    d = df[df.city == city].copy()
    # Lag/target on the FULL daily series first — "tomorrow" is the next calendar day.
    d["pm2_5_yest"] = d["pm2_5_mean"].shift(1)
    d["target"] = d["pm2_5_mean"].shift(-1)
    d = d.dropna().reset_index(drop=True)
    # Oct-Nov only, and only rows whose target day is also Oct-Nov.
    d = d[d.date.dt.month.isin([10, 11]) & d.date.add(pd.Timedelta(days=1)).dt.month.isin([10, 11])].reset_index(drop=True)
    n_test = int(round(len(d) * 0.20))
    train, test = d.iloc[:-n_test], d.iloc[-n_test:]
    base_mae = mean_absolute_error(test["target"], test["pm2_5_yest"])
    ridge = Ridge(alpha=1.0).fit(train[FEATS], train["target"])
    rf = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1).fit(train[FEATS], train["target"])
    ridge_mae = mean_absolute_error(test["target"], ridge.predict(test[FEATS]))
    rf_mae = mean_absolute_error(test["target"], rf.predict(test[FEATS]))
    rows.append({"city": city, "n_train": len(train), "n_test": len(test),
                 "test": f"{test.date.min().date()} to {test.date.max().date()}",
                 "baseline_MAE": round(base_mae, 2), "ridge_MAE": round(ridge_mae, 2),
                 "rf_MAE": round(rf_mae, 2),
                 "ridge_gain_%": round(100 * (base_mae - ridge_mae) / base_mae, 1)})
    t = test[["date", "pm2_5_mean", "pm2_5_yest", "target"]].copy()
    t["ridge_pred"] = ridge.predict(test[FEATS]).round(2)
    t["rf_pred"] = rf.predict(test[FEATS]).round(2)
    t.to_csv(f"data/test_predictions_{city.lower()}.csv", index=False)
    d.to_csv(f"data/oct_nov_{city.lower()}.csv", index=False)
    print(f"{city}: train {len(train)} days, test {len(test)} days ({test.date.min().date()} to {test.date.max().date()})")
    print(f"   baseline MAE {base_mae:.2f} | Ridge MAE {ridge_mae:.2f} ({100*(base_mae-ridge_mae)/base_mae:+.1f}% vs baseline) | RF MAE {rf_mae:.2f}")

results = pd.DataFrame(rows)
results"""),
md("""### Reading the result — honestly

- **Delhi: the model wins clearly.** Ridge MAE 22.83 µg/m³ vs baseline 29.00 — **21.3% better**. On the 60 test days the Ridge forecast put 23 days above 100 and the actual count was 22, so it is usable as a next-day warning signal for Delhi.
- **Chennai: the model does NOT beat the baseline.** Ridge MAE 13.69 vs baseline 13.29 — **3.0% worse**; RandomForest is worse still (14.77). Chennai's PM2.5 is low (mean 23.9) and varies little day to day, so "tomorrow = today" is already hard to beat, and the weather features add noise rather than signal. This is reported as it is — the model is not claimed to win everywhere.
- **Why the model still misses badly on some Delhi days:** the worst test miss was 14 Nov 2026 — actual next-day PM2.5 was 74 after a day at 177, but Ridge predicted 152. Nothing in today's weather announces a sudden clear-out, so the model reacts a day late to sharp falls (and spikes). A warning system built on this must say how uncertain it is, not just give one number.
"""),
code("""fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
for ax, city in zip(axes, ["Delhi", "Chennai"]):
    t = pd.read_csv(f"data/test_predictions_{city.lower()}.csv", parse_dates=["date"])
    ax.plot(t.date, t.target, "o-", ms=3, lw=1, color="#c0392b", label="Actual next-day PM2.5")
    ax.plot(t.date, t.ridge_pred, "s-", ms=3, lw=1, color="#2471a3", label="Ridge forecast")
    ax.plot(t.date, t.pm2_5_yest, "--", lw=0.8, color="grey", label="Persistence (today = tomorrow)")
    ax.axhline(100, color="#c0392b", ls=":", lw=0.8)
    ax.set_title(f"{city} — test set (Oct–Nov 2026): actual vs forecast next-day PM2.5")
    ax.set_ylabel("PM2.5 (µg/m³)")
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(alpha=0.2)
axes[1].set_xlabel("Date (2026)")
fig.tight_layout()
fig.savefig("chart_forecast_vs_actual.png", dpi=150)
plt.show()"""),
md("""## Step 4 — The public warning: draft, mark, correct

**AI-drafted warning (as an AI assistant would write it) for a day when next-day PM2.5 is forecast above 100:**

> "Delhi's air will be very bad tomorrow, with PM2.5 crossing 200. All children, elderly people and asthma patients across Delhi-NCR must stay indoors all day, schools should shut, and everyone must wear an N95 mask outdoors. Outdoor workers should not work tomorrow."

**Marking it — what is wrong with this draft:**
1. **A number the data does not support:** "crossing 200" — the forecast is only "above 100"; the model's Delhi test MAE is ~23 µg/m³, so a precise 200 is invented.
2. **A place the data does not cover:** "across Delhi-NCR" — the model was trained on Delhi city only, not Gurugram, Noida or Ghaziabad.
3. **Orders the data does not support:** "schools should shut" and "outdoor workers should not work tomorrow" — a PM2.5 forecast cannot decide school closures or stop work; those are authority decisions, and a day's lost wages is a real cost the data says nothing about.
4. **"Must stay indoors all day"** overstates it: the advice the report actually supports is to *limit prolonged outdoor exertion*, not a ban on going outside.
5. **A group the data does not name:** the data names no groups at all — the groups (children, elderly, asthma patients) come from the Business Today health advisory, not from the dataset. They are fine to mention only because the report names them, and the warning must say so.

**Corrected warning (3 lines, only what the results support):**

> Tomorrow's PM2.5 in Delhi is forecast above 100 µg/m³ (modelled data, not a station reading; our forecast is typically off by about 23 µg/m³).
> Children, older people and people with asthma should limit prolonged outdoor exertion tomorrow, especially in the early morning, and wear a well-fitted N95 mask if they must go out.
> This is a city-level modelled forecast for Delhi only — check CPCB/SAFAR for the official reading before deciding anything.

## Optional extra — CPCB real-time AQI

Attempted: the public data.gov.in endpoint for CPCB real-time AQI (resource 3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69) was tried twice with the public demo key and once without a key. **It returned nothing (empty response / timed out) — so no live CPCB reading could be fetched and none is reported.** A real API key from data.gov.in would be needed. This step is not marked, and nothing was invented in its place.

## What I learned and what I'd change

A simple baseline is a serious opponent: in Chennai it beat both of my models, and in Delhi it still won on the days PM2.5 swung suddenly. Weather helps where pollution is high and wind matters (Delhi) and hurts where it is low and flat (Chennai). Next I would add the previous 2–3 days of PM2.5 as features, try a log-scale target, and — most importantly — report a range ("about 90–140") instead of one number, because a warning that hides its error is worse than no warning.
"""),
]
nbf.write(nb, "bad_air_forecast.ipynb")
print("notebook written:", len(nb.cells), "cells")

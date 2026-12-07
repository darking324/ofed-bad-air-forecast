# Warn a city a day ahead about bad air

**OfEd Campus Program, Brief 2 (Machine Learning & Data Science) — Abhishek Kumar, B.Tech CSE (AI & ML), Sharda University**

Can a small model warn a city one day before a bad-air day (next-day PM2.5 above 100 µg/m³), and can it beat the simple guess "tomorrow will be like today"?

## Results (test set: Oct–Nov 2026, 60 days each)

| City | Baseline MAE (persistence) | Ridge model MAE | Verdict |
|---|---|---|---|
| Delhi | 29.00 µg/m³ | **22.83 µg/m³** | Model wins — 21.3% better |
| Chennai | 13.29 µg/m³ | 13.69 µg/m³ | Model **loses** — 3.0% worse |

RandomForest was also tried (Delhi 27.12, Chennai 14.77) — worse than Ridge in both cities. The honest headline: the model beats the simple guess in Delhi, where pollution is high and wind matters, but not in Chennai, where PM2.5 is low and flat.

## Files

- `bad_air_forecast.ipynb` — the full analysis, executed end to end (load → join → chart → model → MAE → warning)
- `bad_air_forecast.pdf` — the notebook exported as PDF (6 pages)
- `bad_air_forecast.html` — the notebook as HTML
- `chart_pm25_wind.png` — daily PM2.5 vs wind speed, Oct–Nov 2022–2026, Delhi + Chennai
- `chart_forecast_vs_actual.png` — test-set actual vs Ridge forecast, both cities
- `SUBMISSION_DRAFT.md` — the 300–600-word OfEd answer text (596 words)
- `data/` — the two source CSVs from Hugging Face, the joined file, Oct–Nov city files, and test-set predictions
- `analysis.py`, `charts.py`, `build_notebook.py` — the scripts that produced the numbers, charts and notebook

## Data

**Source:** Hugging Face dataset [AkshayKarthick/india-weather-air-quality](https://huggingface.co/datasets/AkshayKarthick/india-weather-air-quality) — `air_quality_daily.csv` (`pm2_5_mean`) and `weather_daily.csv` (`wind_speed_10m_max`, `temperature_2m_mean`, `relative_humidity_2m_mean`), joined on date + city. 50 cities, air quality from 2022-08-05, weather from 2020-01-01, both to 2026-12-05.

**Important:** these are **modelled values from Open-Meteo (CAMS global model for air quality, ERA5/IFS for weather), NOT CPCB station readings**. Nothing here is a measurement from a monitoring station, and none of it should be used for health or policy decisions. For official forecasts use CPCB / SAFAR / IITM.

**Step 1 source:** Business Today, 17 Nov 2026 — "Delhi pollution: Air quality turns 'poor' again as AQI rises to 246" — https://www.businesstoday.in/india/story/delhi-pollution-air-quality-turns-poor-again-as-aqi-rises-to-246-ncr-cities-remain-in-grip-of-smog-567745-2026-11-17

## Method

- **Cities:** Delhi and Chennai (one Tamil Nadu city, as the brief asks).
- **Window:** October + November, 2022–2026 (300 usable days per city).
- **Target:** next-day `pm2_5_mean`. Lag/target built on the full daily series first, so "tomorrow" is always the next calendar day.
- **Features (all known on forecast day):** yesterday's PM2.5, max wind speed, mean temperature, mean relative humidity.
- **Split:** chronological — last 20% as test (Oct–Nov 2026, 60 days); train on Oct–Nov 2022–2025 (240 days). Same setup for both cities.
- **Metric:** mean absolute error (MAE) in µg/m³.

## How to run

```bash
python3 -m venv .venv && .venv/bin/pip install pandas numpy scikit-learn matplotlib huggingface_hub nbformat nbconvert jupyter_client ipykernel
.venv/bin/python analysis.py        # numbers + test predictions
.venv/bin/python charts.py          # PNG charts
.venv/bin/python build_notebook.py  # builds the notebook, then execute it:
.venv/bin/jupyter nbconvert --to notebook --execute bad_air_forecast.ipynb --output bad_air_forecast.ipynb --allow-errors
```

The two source CSVs are already in `data/`; the scripts re-download them from Hugging Face if missing.

## Honest limits

- Modelled data, not station readings (see above).
- The model reacts a day late to sudden spikes and clear-outs — worst Delhi miss: 14 Nov 2026, actual 74 µg/m³ after 177 the day before, model predicted 152.
- In Chennai the model loses to persistence; weather features add noise where PM2.5 is low and flat.
- Optional extra (CPCB real-time AQI via data.gov.in) could not be done: the public endpoint returned nothing with and without the demo key. No live AQI is reported anywhere here.
- The Chennai wind spike near 45 km/h in the chart is a real cyclone-period reading (Oct 2025), not an error.

# OfEd Brief 2 — Warn a city a day ahead about bad air

## 1 What I did

I built a next-day PM2.5 forecast for Delhi and Chennai to test whether a small model beats 'tomorrow will be like today'. I used the Hugging Face dataset "India weather and air quality" (AkshayKarthick), joined daily air-quality and weather files on date and city, and trained a Ridge regression model on October–November data, 2022–2026. These are modelled Open-Meteo/CAMS values, not CPCB station readings.

## 2 Steps

**Step 1 — The report.** Business Today, 17 Nov 2026: Delhi's AQI hit 246 ("poor"), the 16th straight day at "poor" or worse, PM2.5 the main pollutant, calm foggy air trapping it. Children, older adults and people with asthma or heart disease are hurt most. A one-day warning lets them limit outdoor exertion, avoid early mornings, and wear an N95 mask.

**Step 2 — The data and chart.** I charted daily PM2.5 next to wind speed for October–November (air_quality_daily.csv, weather_daily.csv). Delhi crosses 100 µg/m³ on 102 of 305 days; Chennai never does. In Delhi, wind and PM2.5 move in opposite directions (correlation −0.41); in Chennai the link is weak (+0.15).

**Step 3 — Baseline vs model.** Baseline: tomorrow's PM2.5 = today's. Model: Ridge regression predicting next-day PM2.5 from yesterday's PM2.5 plus wind, temperature and humidity. Same for both cities; last 20% (Oct–Nov 2026, 60 days) as test set; MAE as the metric.

**Step 4 — The warning.** I drafted a public warning as an AI assistant would, marked every unsupported claim, and rewrote it in three lines (see Results).

## 3 Results

Chart (PM2.5 vs wind, Oct–Nov, both cities): https://raw.githubusercontent.com/darking324/ofed-bad-air-forecast/main/chart_pm25_wind.png

MAE, test set (60 days each): Delhi — baseline 29.00 µg/m³, Ridge 22.83 µg/m³ (21.3% better); Chennai — baseline 13.29 µg/m³, Ridge 13.69 µg/m³ (3.0% worse). The model wins in Delhi but not in Chennai, where PM2.5 is low and flat. Worst Delhi miss: 14 Nov, actual 74, model said 152.

AI-drafted warning: "Delhi's air will be very bad tomorrow, with PM2.5 crossing 200. All children, elderly people and asthma patients across Delhi-NCR must stay indoors all day, schools should shut, and everyone must wear an N95 mask outdoors. Outdoor workers should not work tomorrow." Marks: "crossing 200" invented (forecast: only "above 100", error ~23); "Delhi-NCR" not covered (Delhi city only); "schools should shut" / "outdoor workers should not work" are decisions data cannot support; groups named come from the Business Today advisory, not the data.

Corrected warning: "Tomorrow's PM2.5 in Delhi is forecast above 100 µg/m³ (modelled data, not a station reading; typically off by ~23). Children, older people and people with asthma should limit prolonged outdoor exertion tomorrow, especially early morning, and wear a well-fitted N95 mask if they must go out. City-level modelled forecast for Delhi only — check CPCB/SAFAR for the official reading."

## 4 Optional extra

I tried the CPCB real-time API on data.gov.in (with and without the demo key). It returned nothing, so no live AQI could be fetched.

## 5 What I learned and what I'd change

In Chennai the simple baseline beat both my models. Weather helps where pollution is high (Delhi) and hurts where it is low and flat (Chennai). Next I would add the previous 2–3 days of PM2.5 as features and report a range ("about 90–140") instead of one number — a warning that hides its error is worse than no warning.

## 6 AI-use note

I used Muse (an AI coding assistant) as a pair programmer: it drafted the code, charts and notebook; I read, ran and checked every line and number, verifying the dataset files, the join, the MAE numbers and both charts. The AI-use note is this last line.

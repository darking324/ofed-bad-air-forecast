import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 10})

df = pd.read_csv("data/joined_delhi_chennai_all.csv", parse_dates=["date"])

# --- Chart 1: Oct-Nov daily PM2.5 vs wind speed, both cities (all years, chronological) ---
fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=False)
for ax, city in zip(axes, ["Delhi", "Chennai"]):
    d = df[(df.city == city) & (df.date.dt.month.isin([10, 11]))].copy()
    d["label"] = d.date.dt.strftime("%b %Y")
    x = np.arange(len(d))
    ax.plot(x, d.pm2_5_mean, color="#c0392b", lw=0.8, label="PM2.5 (µg/m³)")
    ax.axhline(100, color="#c0392b", ls="--", lw=0.8, alpha=0.6)
    ax.set_ylabel("PM2.5 (µg/m³)", color="#c0392b")
    ax.set_ylim(0, max(320, d.pm2_5_mean.max() * 1.05))
    ax2 = ax.twinx()
    ax2.plot(x, d.wind_speed_10m_max, color="#2471a3", lw=0.8, label="Wind speed (km/h)")
    ax2.set_ylabel("Wind speed max (km/h)", color="#2471a3")
    ax2.set_ylim(0, 45)
    ax.set_title(f"{city} — daily PM2.5 vs max wind speed, October–November (2022–2026)")
    # year separators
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
plt.close(fig)

# --- Chart 2: test set (Oct-Nov 2026) actual vs Ridge forecast, Delhi ---
fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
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
plt.close(fig)
print("charts saved")
import os
for f in ["chart_pm25_wind.png", "chart_forecast_vs_actual.png"]:
    print(f, os.path.getsize(f), "bytes")

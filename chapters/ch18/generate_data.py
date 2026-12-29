"""Chapter 18 (Volume 2): synthetic weekly emergency department (ED) visits for influenza-like illness (ILI) in a region, 8 years (416 weeks starting 2018-01-01). Seed 19. Run from any directory.
Truth (known by construction), expected visits mu_t = 230 x trend x season x holiday x shift x outbreak:
  trend   exp(0.025 t / 52): +2.5% per year;
  season  1 + 0.35 cos(2 pi (w - 5) / 52.18): winter peak near week 5, +-35%;
  holiday weeks 52 and 1: x0.90 (fewer visits), the week after (week 2): x1.05;
  shift   x0.88 from week 313 (2023-12-25, the last week of 2023): a walk-in respiratory clinic diverts 12% of ED visits (an intervention for the interrupted time series);
  outbreak weeks 395-400 (2025-07 to 2025-08, a summer outbreak): x1.55, x1.80, x1.90, x1.70, x1.45, x1.25.
Counts are negative binomial (gamma-Poisson) with size 60, so the variance exceeds the mean (variance = mu + mu^2 / 60).
Files: ili_weekly.csv (what an analyst sees: week, week_start, visits, holiday_week), ili_truth.csv (mu, outbreak factor, shift factor: by construction).
"""
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(19); n = 416; t = np.arange(1, n + 1); start = pd.Timestamp("2018-01-01"); dates = start + pd.to_timedelta((t - 1) * 7, unit="D")
woy = np.minimum(((dates.dayofyear.to_numpy() - 1) // 7) + 1, 52)  # week of year 1..52
trend = np.exp(0.025 * t / 52); season = 1 + 0.35 * np.cos(2 * np.pi * (woy - 5) / 52.18)
hol = np.where((woy == 52) | (woy == 1), 0.90, np.where(woy == 2, 1.05, 1.0)); shift = np.where(t >= 313, 0.88, 1.0)
out = np.ones(n); out[394:400] = [1.55, 1.80, 1.90, 1.70, 1.45, 1.25]
mu = 230 * trend * season * hol * shift * out
size = 60.0; lam = rng.gamma(size, mu / size); y = rng.poisson(lam)
pd.DataFrame({"week": t, "week_start": dates.strftime("%Y-%m-%d"), "week_of_year": woy, "visits": y, "holiday_week": ((woy == 52) | (woy == 1)).astype(int)}).to_csv(HERE / "data/ili_weekly.csv", index=False)
pd.DataFrame({"week": t, "mu": np.round(mu, 2), "outbreak_factor": out, "shift_factor": shift}).to_csv(HERE / "data/ili_truth.csv", index=False)
print("weeks", n, "mean visits", y.mean().round(1), "max", y.max(), "week of max", int(t[np.argmax(y)]), "peak seasonal weeks mean", y[woy <= 8].mean().round(1), "summer mean", y[(woy >= 24) & (woy <= 36)].mean().round(1))
print("last 12 weeks truth mean", mu[-12:].round(0), "outbreak weeks y", y[394:400])

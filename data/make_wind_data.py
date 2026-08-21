"""
Generate a synthetic 20-year hourly wind series for a North-European onshore site.

The planner needs a long hourly record at hub height to do weather-risk work:
rebuild the same plan in many historical years and read off a cost distribution.
This script produces such a record from a documented statistical model rather
than shipping measured data, so the repository is self-contained.

The model reproduces the four properties the scheduler actually reacts to:

  1. Weibull marginal (k = 2.0)      — the standard onshore wind-speed law.
  2. Seasonality                     — windy winters, calm summers. This is what
                                       makes "lift in summer" the winning move,
                                       so it must be present or the whole
                                       optimisation problem disappears.
  3. Hourly persistence (AR-1)       — calm spells arrive in blocks. Independent
                                       hourly draws would hand the scheduler a
                                       fresh 5-hour lift window almost every day
                                       and make the constraint trivially easy.
  4. Inter-annual variation          — some years are simply worse. Without it
                                       the P50/P90 spread collapses to nothing.

Method: draw an AR(1) Gaussian process, map it through the normal CDF to
uniforms, then through the Weibull quantile function whose scale varies with
season and year. That preserves the correlation structure while forcing the
correct marginal distribution.

Usage:  python data/make_wind_data.py [--out data/WindData.csv] [--seed 20260820]
"""
from __future__ import annotations

import argparse
import math
import os

import numpy as np

# --- site parameters (a plausible North-German inland site at 100 m) ---------
START = "2006-05-01"
YEARS = 20
WEIBULL_K = 2.0             # shape; 2.0 is the Rayleigh case used for onshore
MEAN_WINTER = 10.5          # m/s, January mean at 100 m
MEAN_SUMMER = 7.0           # m/s, July mean at 100 m
PEAK_DAY = 15               # day-of-year of the windiest part of the season
AR1_RHO = 0.95              # hour-to-hour correlation of the latent process
DIURNAL_AMP = 0.30          # m/s; weak at 100 m, slight nocturnal maximum
INTERANNUAL_SD = 0.06       # relative sd of a year's overall windiness

_GAMMA_1P5 = math.gamma(1.0 + 1.0 / WEIBULL_K)   # E[Weibull] = scale * this


def _norm_cdf(x: np.ndarray) -> np.ndarray:
    """Standard normal CDF via erf (keeps scipy out of the dependency list)."""
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def generate(seed: int = 20260820) -> "np.ndarray":
    rng = np.random.default_rng(seed)

    import pandas as pd
    index = pd.date_range(START, periods=YEARS * 8766, freq="h")

    # --- latent AR(1) Gaussian process -> uniforms ---------------------------
    n = len(index)
    z = np.empty(n)
    z[0] = rng.standard_normal()
    innovation_sd = math.sqrt(1.0 - AR1_RHO ** 2)
    noise = rng.standard_normal(n) * innovation_sd
    for i in range(1, n):
        z[i] = AR1_RHO * z[i - 1] + noise[i]
    u = np.clip(_norm_cdf(z), 1e-9, 1 - 1e-9)

    # --- seasonally + annually varying Weibull scale -------------------------
    doy = index.dayofyear.to_numpy()
    season = np.cos(2.0 * math.pi * (doy - PEAK_DAY) / 365.25)
    mean_ms = 0.5 * (MEAN_WINTER + MEAN_SUMMER) + \
              0.5 * (MEAN_WINTER - MEAN_SUMMER) * season

    year_ids = index.year.to_numpy()
    factors = {y: 1.0 + rng.normal(0.0, INTERANNUAL_SD)
               for y in np.unique(year_ids)}
    mean_ms = mean_ms * np.array([factors[y] for y in year_ids])

    # weak nocturnal maximum at hub height
    mean_ms = mean_ms + DIURNAL_AMP * np.cos(
        2.0 * math.pi * (index.hour.to_numpy() - 3) / 24.0)

    scale = mean_ms / _GAMMA_1P5
    speed = scale * (-np.log(1.0 - u)) ** (1.0 / WEIBULL_K)

    return index, np.round(speed, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--out", default=os.path.join(here, "WindData.csv"))
    ap.add_argument("--seed", type=int, default=20260820)
    args = ap.parse_args()

    index, speed = generate(args.seed)

    # Two-row header: the units row on line 2 mirrors the layout SCADA and
    # met-mast exports use, and the loader is written to skip it.
    with open(args.out, "w", encoding="utf-8", newline="") as fh:
        fh.write("TimeStamp,MeanWindSpeed_100m|Mean wind speed\n")
        fh.write(",[m/s]\n")
        for ts, v in zip(index, speed):
            fh.write(f"{ts.strftime('%d/%m/%Y %H:%M')},{v}\n")

    import pandas as pd
    s = pd.Series(speed, index=index)
    print(f"wrote {args.out}")
    print(f"  rows      {len(s):,}  ({s.index.min()} .. {s.index.max()})")
    print(f"  mean      {s.mean():.2f} m/s")
    print(f"  Jan/Jul   {s[s.index.month == 1].mean():.2f} / "
          f"{s[s.index.month == 7].mean():.2f} m/s")
    print(f"  <=8 m/s   {(s <= 8).mean() * 100:.1f}% of hours  (blade lift)")
    print(f"  <=9 m/s   {(s <= 9).mean() * 100:.1f}% of hours  (main lifts)")


if __name__ == "__main__":
    main()

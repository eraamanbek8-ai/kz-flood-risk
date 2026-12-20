"""FAKE data with the same shape as the Open-Meteo answers.

Used by the tests and by ``run_analysis.py --demo`` so the whole pipeline
can be tried without internet. Never put numbers from here in a report.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def fake_weather(start: str, end: str, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    doy = dates.dayofyear.to_numpy()
    temp = -12 * np.cos(2 * np.pi * (doy - 15) / 365) + 4 + rng.normal(0, 4, len(dates))
    wet = rng.random(len(dates)) < 0.3
    precip = np.where(wet, rng.gamma(1.5, 2.5, len(dates)), 0.0)
    snow_share = np.clip((1 - temp) / 4, 0, 1)
    frame = pd.DataFrame(
        {
            "precipitation_sum": precip,
            "rain_sum": precip * (1 - snow_share),
            "snowfall_sum": precip * snow_share * 0.7,  # cm, ~1 cm per 1.4 mm water
            "temperature_2m_max": temp + 5,
            "temperature_2m_min": temp - 5,
        },
        index=pd.DatetimeIndex(dates, name="date"),
    )
    frame["temperature_2m_mean"] = temp
    return frame


def fake_discharge(weather: pd.DataFrame, seed: int = 1) -> pd.DataFrame:
    """Discharge that rises with last winter's snow - so the model has a signal."""
    rng = np.random.default_rng(seed)
    dates = weather.index
    base = 40 + rng.normal(0, 3, len(dates))
    q = pd.Series(base, index=dates)
    for year in sorted(set(dates.year)):
        snow = weather["snowfall_sum"].loc[f"{year - 1}-11-01":f"{year}-03-31"].sum()
        autumn = weather["precipitation_sum"].loc[f"{year - 1}-09-01":f"{year - 1}-10-31"].sum()
        peak = 4 * snow + 2 * autumn + rng.normal(0, 40)
        days = pd.date_range(f"{year}-03-15", f"{year}-06-15", freq="D")
        shape = np.exp(-0.5 * ((np.arange(len(days)) - 30) / 10) ** 2)
        q.loc[q.index.intersection(days)] += (peak * shape)[: len(q.index.intersection(days))]
    return pd.DataFrame({"river_discharge": q.clip(lower=0)})

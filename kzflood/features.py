"""Turn daily series into one row of flood drivers per year.

Spring floods on the steppe rivers of northern and western Kazakhstan are
mostly snowmelt floods. Three things make them worse:

1. a lot of snow over the winter (more water stored on the ground),
2. a wet autumn before the soil freezes (frozen wet soil soaks up little
   meltwater, so more of it runs off into the rivers),
3. rain in March-April on top of melting snow.

All three were reported before the spring 2024 floods. For a "flood year"
Y the features are:

* ``autumn_precip_mm``  precipitation 1 Sep - 31 Oct of year Y-1
* ``winter_snowfall_cm`` fresh snowfall 1 Nov (Y-1) - 31 Mar (Y)
* ``spring_rain_mm``    rain 1 Mar - 30 Apr of year Y
* ``thaw_onset_doy``    first day of year (after 1 Feb) when the 3-day mean
                        temperature stays above 0 deg C (descriptive only)
* ``peak_discharge``    highest daily river discharge 1 Mar - 30 Jun of Y
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _window_sum(series: pd.Series, start: str, end: str) -> float:
    part = series.loc[start:end]
    # Require most of the window to be present, otherwise the sum is misleading
    expected = (pd.Timestamp(end) - pd.Timestamp(start)).days + 1
    if part.notna().sum() < 0.9 * expected:
        return np.nan
    return float(part.sum())


def thaw_onset_doy(temp_mean: pd.Series, year: int) -> float:
    """Day of year when the 3-day rolling mean temperature first goes above 0."""
    spring = temp_mean.loc[f"{year}-02-01":f"{year}-05-31"]
    if spring.empty:
        return np.nan
    rolling = spring.rolling(3, min_periods=3).mean()
    above = rolling[rolling > 0]
    if above.empty:
        return np.nan
    return float(above.index[0].dayofyear)


def seasonal_features(weather: pd.DataFrame, years: list[int]) -> pd.DataFrame:
    rows = []
    for year in years:
        rows.append(
            {
                "year": year,
                "autumn_precip_mm": _window_sum(
                    weather["precipitation_sum"], f"{year - 1}-09-01", f"{year - 1}-10-31"
                ),
                "winter_snowfall_cm": _window_sum(
                    weather["snowfall_sum"], f"{year - 1}-11-01", f"{year}-03-31"
                ),
                "spring_rain_mm": _window_sum(
                    weather["rain_sum"], f"{year}-03-01", f"{year}-04-30"
                ),
                "thaw_onset_doy": thaw_onset_doy(weather["temperature_2m_mean"], year),
            }
        )
    return pd.DataFrame(rows).set_index("year")


def spring_peaks(discharge: pd.DataFrame, years: list[int]) -> pd.DataFrame:
    rows = []
    for year in years:
        spring = discharge["river_discharge"].loc[f"{year}-03-01":f"{year}-06-30"].dropna()
        if len(spring) < 100:  # incomplete season
            rows.append({"year": year, "peak_discharge": np.nan, "peak_date": pd.NaT})
            continue
        rows.append(
            {
                "year": year,
                "peak_discharge": float(spring.max()),
                "peak_date": spring.idxmax(),
            }
        )
    return pd.DataFrame(rows).set_index("year")

"""Download daily weather and river discharge from Open-Meteo (no API key).

* Weather: Historical Weather API (ERA5 reanalysis)
  https://open-meteo.com/en/docs/historical-weather-api
* River discharge: Flood API (Copernicus GloFAS, ~5 km grid)
  https://open-meteo.com/en/docs/flood-api

Responses are cached as CSV files in ``data/raw`` so the analysis can be
re-run offline and the API is not called again and again.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import requests

from .stations import SEARCH_RADIUS_DEG, SEARCH_STEP_DEG, Station

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FLOOD_URL = "https://flood-api.open-meteo.com/v1/flood"

WEATHER_VARS = [
    "precipitation_sum",  # mm, rain + snow water
    "rain_sum",  # mm
    "snowfall_sum",  # cm of fresh snow
    "temperature_2m_max",  # deg C
    "temperature_2m_min",  # deg C
]

USER_AGENT = "kz-flood-risk/0.1 (student research project)"


def daily_json_to_frame(payload: dict) -> pd.DataFrame:
    """Turn an Open-Meteo JSON answer into a DataFrame indexed by date."""
    if payload.get("error"):
        raise RuntimeError(f"Open-Meteo error: {payload.get('reason')}")
    daily = payload.get("daily")
    if not daily or "time" not in daily:
        raise ValueError("The response has no 'daily' block")
    frame = pd.DataFrame(daily)
    frame["time"] = pd.to_datetime(frame["time"])
    frame = frame.set_index("time").sort_index()
    frame.index.name = "date"
    return frame.astype(float)


def _get_json(url: str, params: dict, retries: int = 3) -> dict:
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            response = requests.get(
                url, params=params, timeout=90, headers={"User-Agent": USER_AGENT}
            )
            if response.status_code == 400:
                # Open-Meteo explains bad requests in the JSON body
                raise RuntimeError(response.json().get("reason", response.text))
            response.raise_for_status()
            return response.json()
        except (requests.ConnectionError, requests.Timeout) as error:
            last_error = error
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Could not reach {url}: {last_error}")


def _cached(path: Path, download) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path, index_col="date", parse_dates=True)
    frame = download()
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path)
    return frame


def fetch_weather(station: Station, start: str, end: str, cache_dir: Path) -> pd.DataFrame:
    """Daily weather for one station between two ISO dates (inclusive)."""

    def download() -> pd.DataFrame:
        params = {
            "latitude": station.latitude,
            "longitude": station.longitude,
            "start_date": start,
            "end_date": end,
            "daily": ",".join(WEATHER_VARS),
            "timezone": "Asia/Almaty",
        }
        frame = daily_json_to_frame(_get_json(ARCHIVE_URL, params))
        frame["temperature_2m_mean"] = (
            frame["temperature_2m_max"] + frame["temperature_2m_min"]
        ) / 2
        return frame

    return _cached(Path(cache_dir) / f"{station.key}_weather_{start}_{end}.csv", download)


def grid_around(lat: float, lon: float, radius: float, step: float) -> list[tuple[float, float]]:
    """Points on a square grid of +-radius degrees around (lat, lon)."""
    n = int(round(radius / step))
    return [
        (round(lat + i * step, 4), round(lon + j * step, 4))
        for i in range(-n, n + 1)
        for j in range(-n, n + 1)
    ]


def pick_main_channel(payloads: list[dict], points: list[tuple[float, float]]) -> dict:
    """Choose the grid point whose GloFAS cell has the largest mean discharge.

    On a coarse grid the biggest flow nearby is the main river, while
    tributaries and dry cells carry much less water.
    """
    best = None
    for (lat, lon), payload in zip(points, payloads):
        series = daily_json_to_frame(payload)["river_discharge"].dropna()
        if series.empty:
            continue
        mean = float(series.mean())
        if best is None or mean > best["mean_discharge"]:
            best = {"latitude": lat, "longitude": lon, "mean_discharge": round(mean, 1)}
    if best is None:
        raise RuntimeError("No river discharge found anywhere near the station")
    return best


def main_river_cell(station: Station, cache_dir: Path, radius: float = SEARCH_RADIUS_DEG,
                    step: float = SEARCH_STEP_DEG) -> dict:
    """Find (and cache) the GloFAS cell on the main river near a station."""
    # The search square is part of the file name, so changing the radius
    # never reuses a cell chosen on a smaller grid.
    path = Path(cache_dir) / (f"{station.key}_river_cell_{station.latitude}_{station.longitude}"
                              f"_r{radius}_s{step}.json")
    if path.exists():
        return json.loads(path.read_text())
    points = grid_around(station.latitude, station.longitude, radius, step)
    params = {
        # Open-Meteo accepts many locations in one request, comma-separated
        "latitude": ",".join(str(p[0]) for p in points),
        "longitude": ",".join(str(p[1]) for p in points),
        "start_date": "2018-01-01",  # 2 years keep the request small
        "end_date": "2019-12-31",  # inside the GloFAS v4 reanalysis period
        "daily": "river_discharge",
    }
    payload = _get_json(FLOOD_URL, params)
    payloads = payload if isinstance(payload, list) else [payload]
    cell = pick_main_channel(payloads, points)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cell, indent=2))
    return cell


def fetch_discharge(station: Station, start: str, end: str, cache_dir: Path,
                    snap: bool = True) -> pd.DataFrame:
    """Daily river discharge (m3/s) on the main river next to the station.

    With ``snap=True`` the GloFAS cell with the largest flow within ~15 km is
    used (see ``main_river_cell``); with ``snap=False`` the nearest cell.
    """
    if snap:
        cell = main_river_cell(station, cache_dir)
        lat, lon = cell["latitude"], cell["longitude"]
        print(f"  [{station.key}] river cell {lat}, {lon} "
              f"(mean flow {cell['mean_discharge']} m3/s)")
    else:
        lat, lon = station.latitude, station.longitude

    def download() -> pd.DataFrame:
        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": start,
            "end_date": end,
            "daily": "river_discharge",
        }
        return daily_json_to_frame(_get_json(FLOOD_URL, params))

    # The coordinates are part of the file name, so moving a station never
    # reuses discharge downloaded for the old point.
    frame = _cached(Path(cache_dir) / f"{station.key}_discharge_{lat}_{lon}_{start}_{end}.csv",
                    download)
    frame.attrs["river_cell"] = (lat, lon)
    return frame

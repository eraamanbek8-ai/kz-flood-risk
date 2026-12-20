import numpy as np
import pandas as pd
import pytest

from kzflood.data import daily_json_to_frame
from kzflood.features import seasonal_features, spring_peaks, thaw_onset_doy
from kzflood.risk import (DEFAULT_WEIGHTS, DRIVERS, build_risk_table, evaluate,
                          loo_linear_model, loo_risk_class, major_flood_years, risk_class,
                          zscores)
from kzflood.synthetic import fake_discharge, fake_weather


def test_daily_json_to_frame_reads_open_meteo_shape():
    payload = {
        "daily_units": {"river_discharge": "m³/s"},
        "daily": {"time": ["2024-04-01", "2024-04-02"], "river_discharge": [8.04, 8.75]},
    }
    frame = daily_json_to_frame(payload)
    assert list(frame.columns) == ["river_discharge"]
    assert frame.index[0] == pd.Timestamp("2024-04-01")
    assert frame["river_discharge"].iloc[1] == pytest.approx(8.75)


def test_daily_json_to_frame_raises_on_api_error():
    with pytest.raises(RuntimeError):
        daily_json_to_frame({"error": True, "reason": "bad date"})


def test_winter_snowfall_window_crosses_new_year():
    dates = pd.date_range("2022-09-01", "2023-06-30", freq="D")
    weather = pd.DataFrame(
        {"precipitation_sum": 0.0, "rain_sum": 0.0, "snowfall_sum": 1.0,
         "temperature_2m_mean": -5.0},
        index=dates,
    )
    features = seasonal_features(weather, [2023])
    # 1 Nov 2022 .. 31 Mar 2023 = 30 + 31 + 31 + 28 + 31 = 151 days
    assert features.loc[2023, "winter_snowfall_cm"] == pytest.approx(151)


def test_missing_data_gives_nan_not_a_small_sum():
    dates = pd.date_range("2023-03-01", "2023-03-10", freq="D")  # window mostly missing
    weather = pd.DataFrame(
        {"precipitation_sum": 1.0, "rain_sum": 1.0, "snowfall_sum": 0.0,
         "temperature_2m_mean": 1.0},
        index=dates,
    )
    assert np.isnan(seasonal_features(weather, [2023]).loc[2023, "spring_rain_mm"])


@pytest.mark.parametrize(
    "warm_from, expected_doy",
    [("2024-03-20", 80), ("2024-04-01", 92)],  # day of year; 2024 is a leap year
)
def test_thaw_onset(warm_from, expected_doy):
    dates = pd.date_range("2024-02-01", "2024-05-31", freq="D")
    temp = pd.Series(-5.0, index=dates)
    temp.loc[warm_from:] = 5.0
    # 3-day mean is first > 0 on the 2nd warm day (-5, 5, 5 -> 1.67)
    assert thaw_onset_doy(temp, 2024) == expected_doy + 1


def test_zscores_have_mean_zero():
    table = pd.DataFrame({"winter_snowfall_cm": [1, 2, 3], "autumn_precip_mm": [5, 5, 8],
                          "spring_rain_mm": [0, 10, 20]})
    z = zscores(table)
    assert np.allclose(z.mean(), 0)


def test_risk_class_and_major_floods():
    index = pd.Series(np.arange(9, dtype=float), index=range(2000, 2009))
    classes = risk_class(index)
    assert classes.loc[2000] == "low" and classes.loc[2008] == "high"
    peaks = pd.Series(np.arange(10, dtype=float), index=range(2000, 2010))
    assert major_flood_years(peaks).sum() == 1


def test_model_finds_signal_in_synthetic_data():
    years = list(range(1991, 2025))
    weather = fake_weather("1990-09-01", "2024-06-30", seed=3)
    discharge = fake_discharge(weather, seed=4)
    table = build_risk_table(seasonal_features(weather, years), spring_peaks(discharge, years))
    scores = evaluate(table)
    assert len(table) == len(years)
    # The fake rivers are driven by snow + autumn rain, so the index must rank them well
    assert scores["spearman_index_vs_peak"] > 0.5


def test_grid_around_is_centred():
    from kzflood.data import grid_around

    points = grid_around(50.0, 57.0, radius=0.1, step=0.05)
    assert len(points) == 25
    assert (50.0, 57.0) in points
    assert min(p[0] for p in points) == pytest.approx(49.9)


@pytest.mark.parametrize(
    "means, expected_index",
    [
        ([3.0, 2500.0, 40.0], 1),  # the big river wins over tributaries
        ([float("nan"), 5.0, 1.0], 1),  # cells without data are skipped
    ],
)
def test_pick_main_channel(means, expected_index):
    from kzflood.data import pick_main_channel

    points = [(1.0, 1.0), (2.0, 2.0), (3.0, 3.0)]
    payloads = [
        {"daily": {"time": ["2015-04-01", "2015-04-02"], "river_discharge": [m, m]}}
        for m in means
    ]
    cell = pick_main_channel(payloads, points)
    assert (cell["latitude"], cell["longitude"]) == points[expected_index]


def test_fetch_discharge_parses_and_caches(tmp_path, monkeypatch):
    """The download path, with the network replaced by a fake answer."""
    from kzflood import data
    from kzflood.stations import STATIONS

    calls = []

    class FakeResponse:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"daily": {"time": ["2024-04-10", "2024-04-11"],
                              "river_discharge": [1500.0, 1720.5]}}

    def fake_get(url, params, timeout, headers):
        calls.append((url, params))
        return FakeResponse()

    monkeypatch.setattr(data.requests, "get", fake_get)
    station = STATIONS["oral"]
    first = data.fetch_discharge(station, "2024-04-10", "2024-04-11", tmp_path, snap=False)
    second = data.fetch_discharge(station, "2024-04-10", "2024-04-11", tmp_path, snap=False)
    assert len(calls) == 1
    assert calls[0][0] == data.FLOOD_URL
    assert calls[0][1]["daily"] == "river_discharge"
    assert second["river_discharge"].max() == pytest.approx(1720.5)
    assert first.index.equals(second.index)


def test_main_river_cell_uses_biggest_flow_and_caches(tmp_path, monkeypatch):
    from kzflood import data
    from kzflood.stations import STATIONS

    calls = []

    class FakeResponse:
        status_code = 200

        def __init__(self, n):
            self.n = n

        def raise_for_status(self):
            pass

        def json(self):
            # one answer per grid point; point number 7 is the "main river"
            return [
                {"daily": {"time": ["2015-04-01"], "river_discharge": [900.0 if i == 7 else 3.0]}}
                for i in range(self.n)
            ]

    def fake_get(url, params, timeout, headers):
        calls.append(params)
        return FakeResponse(len(params["latitude"].split(",")))

    monkeypatch.setattr(data.requests, "get", fake_get)
    station = STATIONS["aktobe"]
    cell = data.main_river_cell(station, tmp_path)
    again = data.main_river_cell(station, tmp_path)  # from the cache file
    points = data.grid_around(station.latitude, station.longitude,
                              data.SEARCH_RADIUS_DEG, data.SEARCH_STEP_DEG)
    assert len(points) == 13 * 13
    assert len(calls) == 1
    assert (cell["latitude"], cell["longitude"]) == points[7]
    assert cell == again


def _random_table(n=20, seed=0):
    rng = np.random.default_rng(seed)
    table = pd.DataFrame(rng.gamma(4.0, 20.0, size=(n, 3)), columns=DRIVERS,
                         index=range(2000, 2000 + n))
    table["peak_discharge"] = (3 * table["winter_snowfall_cm"] + table["autumn_precip_mm"]
                               + rng.normal(0, 20, n))
    return table


def test_loo_linear_model_scales_test_year_with_training_stats():
    table = _random_table()
    predicted = loo_linear_model(table)
    year = 2007
    train, test = table.drop(index=year), table.loc[[year]]
    mean, std = train[DRIVERS].mean(), train[DRIVERS].std(ddof=0)
    X = np.column_stack([np.ones(len(train)), ((train[DRIVERS] - mean) / std).to_numpy()])
    coef, *_ = np.linalg.lstsq(X, train["peak_discharge"].to_numpy(), rcond=None)
    x = np.concatenate([[1.0], ((test[DRIVERS] - mean) / std).to_numpy()[0]])
    assert predicted.loc[year] == pytest.approx(x @ coef)


def test_loo_linear_model_ignores_held_out_target():
    table = _random_table()
    changed = table.copy()
    changed.loc[2007, "peak_discharge"] = 1e9
    assert loo_linear_model(changed).loc[2007] == pytest.approx(loo_linear_model(table).loc[2007])


def test_loo_risk_class_boundaries_exclude_held_out_year():
    table = _random_table()
    changed = table.copy()
    changed.loc[2007, DRIVERS] = [1e6, 1e6, 1e6]  # an extreme held-out year
    before, after = loo_risk_class(table), loo_risk_class(changed)
    # The held-out year does not move its own z-score stats or class boundaries ...
    assert after.loc[2007, "loo_class_low"] == pytest.approx(before.loc[2007, "loo_class_low"])
    assert after.loc[2007, "loo_class_high"] == pytest.approx(before.loc[2007, "loo_class_high"])
    assert after.loc[2007, "loo_risk_class"] == "high"
    # ... but it is a training year for every other year
    assert after.loc[2008, "loo_class_high"] != pytest.approx(before.loc[2008, "loo_class_high"])


def test_loo_risk_class_matches_manual_calculation():
    table = _random_table(n=9, seed=1)
    result = loo_risk_class(table)
    year = 2004
    train, test = table.drop(index=year), table.loc[[year]]
    mean, std = train[DRIVERS].mean(), train[DRIVERS].std(ddof=0)
    total = sum(DEFAULT_WEIGHTS.values())
    def index(frame):
        z = (frame[DRIVERS] - mean) / std
        return sum(z[c] * w for c, w in DEFAULT_WEIGHTS.items()) / total
    low, high = index(train).quantile([1 / 3, 2 / 3])
    value = float(index(test).iloc[0])
    expected = "high" if value >= high else "low" if value <= low else "medium"
    assert result.loc[year, "loo_risk_index"] == pytest.approx(value)
    assert result.loc[year, "loo_class_low"] == pytest.approx(low)
    assert result.loc[year, "loo_class_high"] == pytest.approx(high)
    assert result.loc[year, "loo_risk_class"] == expected


def test_history_columns_still_use_all_years():
    table = build_risk_table(_random_table()[DRIVERS], _random_table()[["peak_discharge"]])
    z = zscores(table)
    total = sum(DEFAULT_WEIGHTS.values())
    expected = sum(z[c] * w for c, w in DEFAULT_WEIGHTS.items()) / total
    assert np.allclose(table["risk_index"], expected)
    assert table["risk_class"].equals(risk_class(table["risk_index"]))


def test_evaluate_counts_held_out_class():
    table = pd.DataFrame({
        "risk_index": [0.0, 1.0, 2.0], "peak_discharge": [1.0, 2.0, 3.0],
        "loo_predicted_peak": [1.0, 2.0, 3.0], "major_flood": [False, True, True],
        "risk_class": ["low", "high", "high"], "loo_risk_class": ["low", "medium", "high"],
    })
    scores = evaluate(table)
    assert scores["major_flood_years"] == 2
    assert scores["major_flood_years_rated_high"] == 1


def test_run_analysis_saves_loo_predictions(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "run_analysis.py"
    subprocess.run([sys.executable, str(script), "--demo", "--stations", "oral",
                    "--out", str(tmp_path)], check=True, capture_output=True)
    loo = pd.read_csv(tmp_path / "loo_predictions_demo.csv")
    assert list(loo.columns) == ["station", "year", "peak_discharge", "major_flood",
                                 "loo_predicted_peak", "loo_risk_index", "loo_class_low",
                                 "loo_class_high", "loo_risk_class"]
    assert len(loo) == 34 and loo["loo_predicted_peak"].notna().all()

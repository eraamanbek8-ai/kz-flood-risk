"""A deliberately simple, transparent flood-risk model.

Step 1 - risk index. Each driver is turned into a z-score against the
other years ("how unusual was this winter?"), and the index is the
weighted average of the z-scores. No fitting, easy to explain.

Step 2 - check the index. A year counts as a "major flood year" when its
spring peak discharge is in the top 10 % of all years for that station.
We check how well the index ranks those years (Spearman correlation) and
how many of them fall into the "high" risk class. For that count each year
is held out in turn: the z-score means/stds and the low/medium/high
boundaries come from the other years only. The ``risk_index`` and
``risk_class`` columns (all years) are kept to describe the history.

Step 3 - linear model. An ordinary least-squares fit of peak discharge on
the z-scores, scored with leave-one-out cross-validation so that a year is
never used to predict itself: z-score means/stds are computed from the
training years and the held-out year is scaled with them.

This is a teaching model, not a forecast. Real flood forecasting also needs
snow water equivalent, soil frost depth, ice jams and reservoir operations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DRIVERS = ["winter_snowfall_cm", "autumn_precip_mm", "spring_rain_mm"]
DEFAULT_WEIGHTS = {"winter_snowfall_cm": 0.5, "autumn_precip_mm": 0.25, "spring_rain_mm": 0.25}


def zscores(table: pd.DataFrame, columns: list[str] = DRIVERS,
            reference: pd.DataFrame | None = None) -> pd.DataFrame:
    """z-scores of ``table``; mean and std come from ``reference`` (default: ``table``)."""
    values = table[columns]
    ref = values if reference is None else reference[columns]
    return (values - ref.mean()) / ref.std(ddof=0)


def _weighted_index(z: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    total = sum(weights.values())
    return sum(z[col] * w for col, w in weights.items()) / total


def risk_index(table: pd.DataFrame, weights: dict[str, float] = DEFAULT_WEIGHTS) -> pd.Series:
    z = zscores(table, list(weights))
    return _weighted_index(z, weights).rename("risk_index")


def class_bounds(index: pd.Series) -> tuple[float, float]:
    """The low/high boundaries: the 1/3 and 2/3 quantiles of the index."""
    low, high = index.quantile([1 / 3, 2 / 3])
    return float(low), float(high)


def _classify(index, low: float, high: float):
    return np.where(index >= high, "high", np.where(index <= low, "low", "medium"))


def risk_class(index: pd.Series) -> pd.Series:
    """low / medium / high by thirds of the index distribution."""
    low, high = class_bounds(index)
    return pd.Series(_classify(index, low, high), index=index.index, name="risk_class")


def major_flood_years(peaks: pd.Series, quantile: float = 0.9) -> pd.Series:
    threshold = peaks.quantile(quantile)
    return (peaks >= threshold).rename("major_flood")


def spearman(a: pd.Series, b: pd.Series) -> float:
    both = pd.concat([a, b], axis=1).dropna()
    if len(both) < 3:
        return float("nan")
    return float(both.iloc[:, 0].rank().corr(both.iloc[:, 1].rank()))


def loo_linear_model(table: pd.DataFrame, target: str = "peak_discharge") -> pd.Series:
    """Leave-one-out predictions of the target from the driver z-scores.

    In each iteration the z-score mean/std come from the training years only,
    and the held-out year is scaled with those same values.
    """
    data = table[DRIVERS + [target]].dropna()
    y = data[target].to_numpy()
    predictions = np.empty(len(data))
    for i in range(len(data)):
        keep = np.arange(len(data)) != i
        train, test = data.iloc[keep], data.iloc[[i]]
        X_train = np.column_stack([np.ones(len(train)), zscores(train, DRIVERS).to_numpy()])
        x_test = np.concatenate([[1.0], zscores(test, DRIVERS, reference=train).to_numpy()[0]])
        coef, *_ = np.linalg.lstsq(X_train, y[keep], rcond=None)
        predictions[i] = x_test @ coef
    return pd.Series(predictions, index=data.index, name="loo_predicted_peak")


def loo_risk_class(table: pd.DataFrame,
                   weights: dict[str, float] = DEFAULT_WEIGHTS) -> pd.DataFrame:
    """Risk class of each year with that year held out.

    Same index formula and weights as ``risk_index``, but the z-score
    mean/std and the low/high boundaries are computed from the other years.
    """
    columns = list(weights)
    data = table[columns].dropna()
    rows = []
    for year in data.index:
        train, test = data.drop(index=year), data.loc[[year]]
        train_index = _weighted_index(zscores(train, columns), weights)
        test_index = float(_weighted_index(zscores(test, columns, reference=train), weights).iloc[0])
        low, high = class_bounds(train_index)
        rows.append({"loo_risk_index": test_index, "loo_class_low": low,
                     "loo_class_high": high,
                     "loo_risk_class": str(_classify(test_index, low, high))})
    return pd.DataFrame(rows, index=data.index,
                        columns=["loo_risk_index", "loo_class_low", "loo_class_high",
                                 "loo_risk_class"])


def build_risk_table(features: pd.DataFrame, peaks: pd.DataFrame) -> pd.DataFrame:
    table = features.join(peaks, how="left")
    table["risk_index"] = risk_index(table)
    table["risk_class"] = risk_class(table["risk_index"])
    table["major_flood"] = major_flood_years(table["peak_discharge"])
    table = table.join(loo_linear_model(table))
    table = table.join(loo_risk_class(table))
    return table


def evaluate(table: pd.DataFrame) -> dict[str, float]:
    """Scores; the "rated high" count uses the held-out class (``loo_risk_class``)."""
    major = table[table["major_flood"]]
    return {
        "spearman_index_vs_peak": spearman(table["risk_index"], table["peak_discharge"]),
        "spearman_loo_model_vs_peak": spearman(
            table["loo_predicted_peak"], table["peak_discharge"]
        ),
        "major_flood_years": float(len(major)),
        "major_flood_years_rated_high": float((major["loo_risk_class"] == "high").sum()),
    }

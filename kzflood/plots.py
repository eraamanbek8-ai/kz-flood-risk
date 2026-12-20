"""Figures for the README and the report."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd

HIGHLIGHT = "#d62728"
BASE = "#4c72b0"


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def spring_hydrograph(discharge: pd.DataFrame, year: int, title: str, path: Path) -> Path:
    """Daily discharge Feb-Jun of one year against all other years."""
    q = discharge["river_discharge"].dropna()
    frame = pd.DataFrame({"q": q, "year": q.index.year, "doy": q.index.dayofyear})
    season = frame[(frame["doy"] >= 32) & (frame["doy"] <= 181)]
    others = season[season["year"] != year]
    climate = others.groupby("doy")["q"].quantile([0.1, 0.5, 0.9]).unstack()
    target = season[season["year"] == year].set_index("doy")["q"]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.fill_between(climate.index, climate[0.1], climate[0.9], color=BASE, alpha=0.2,
                    label="10-90% of other years")
    ax.plot(climate.index, climate[0.5], color=BASE, label="median of other years")
    ax.plot(target.index, target.values, color=HIGHLIGHT, linewidth=2, label=str(year))
    ticks = [32, 60, 91, 121, 152, 182]
    ax.set_xticks(ticks, ["Feb", "Mar", "Apr", "May", "Jun", "Jul"])
    ax.set_ylabel("River discharge, m³/s")
    ax.set_title(title)
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    return _save(fig, path)


def driver_bars(table: pd.DataFrame, column: str, label: str, year: int, title: str,
                path: Path) -> Path:
    values = table[column]
    colors = [HIGHLIGHT if y == year else BASE for y in values.index]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(values.index, values.values, color=colors)
    ax.axhline(values.mean(), color="black", linestyle="--", linewidth=1, label="average")
    ax.set_ylabel(label)
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, path)


def risk_vs_peak(table: pd.DataFrame, year: int, title: str, path: Path) -> Path:
    data = table.dropna(subset=["risk_index", "peak_discharge"])
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.scatter(data["risk_index"], data["peak_discharge"], color=BASE)
    for y, row in data.iterrows():
        if y == year or row["major_flood"]:
            ax.annotate(str(y), (row["risk_index"], row["peak_discharge"]),
                        textcoords="offset points", xytext=(4, 4),
                        color=HIGHLIGHT if y == year else "black")
    ax.set_xlabel("Risk index (z-score of winter snow, autumn rain, spring rain)")
    ax.set_ylabel("Spring peak discharge, m³/s")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    return _save(fig, path)


def risk_heatmap(index_by_station: pd.DataFrame, path: Path) -> Path:
    """Rows = stations, columns = years, colour = risk index."""
    fig, ax = plt.subplots(figsize=(12, 0.6 * len(index_by_station) + 1.5))
    image = ax.imshow(index_by_station.to_numpy(), aspect="auto", cmap="RdBu_r",
                      vmin=-2, vmax=2)
    ax.set_yticks(range(len(index_by_station)), index_by_station.index)
    years = list(index_by_station.columns)
    step = max(1, len(years) // 17)
    ax.set_xticks(range(0, len(years), step), years[::step], rotation=45)
    fig.colorbar(image, ax=ax, label="risk index (z-score)")
    ax.set_title("Spring flood risk index by station and year")
    return _save(fig, path)

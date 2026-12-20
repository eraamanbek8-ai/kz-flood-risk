"""Spring flood risk on Kazakhstan's rivers, with a focus on spring 2024.

Usage:
    python run_analysis.py                      # all stations, 1991-2024
    python run_analysis.py --stations oral atyrau --target-year 2024
    python run_analysis.py --demo               # fake data, no internet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from kzflood import plots
from kzflood.data import fetch_discharge, fetch_weather
from kzflood.features import seasonal_features, spring_peaks
from kzflood.risk import build_risk_table, evaluate
from kzflood.stations import STATIONS
from kzflood.synthetic import fake_discharge, fake_weather

ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stations", nargs="+", default=list(STATIONS),
                        choices=list(STATIONS))
    parser.add_argument("--start-year", type=int, default=1991)
    parser.add_argument("--end-year", type=int, default=2024)
    parser.add_argument("--target-year", type=int, default=2024)
    parser.add_argument("--demo", action="store_true",
                        help="use FAKE data instead of downloading (for testing only)")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs")
    return parser.parse_args()


def load(station_key: str, args: argparse.Namespace, seed: int):
    # The first flood year needs weather from the previous autumn
    start = f"{args.start_year - 1}-09-01"
    end = f"{args.end_year}-06-30"
    if args.demo:
        weather = fake_weather(start, end, seed=seed)
        return weather, fake_discharge(weather, seed=seed + 100)
    station = STATIONS[station_key]
    cache = ROOT / "data" / "raw"
    return (fetch_weather(station, start, end, cache),
            fetch_discharge(station, start, end, cache))


def main() -> None:
    args = parse_args()
    years = list(range(args.start_year, args.end_year + 1))
    figures = args.out / ("figures_demo" if args.demo else "figures")
    tables, summary = [], []

    for seed, key in enumerate(args.stations):
        station = STATIONS[key]
        print(f"[{key}] loading data ...")
        weather, discharge = load(key, args, seed)
        table = build_risk_table(seasonal_features(weather, years), spring_peaks(discharge, years))
        scores = evaluate(table)
        name = f"{station.town}, {station.river}"

        plots.spring_hydrograph(discharge, args.target_year,
                                f"{name}: spring {args.target_year} vs other years",
                                figures / f"{key}_hydrograph_{args.target_year}.png")
        plots.driver_bars(table, "winter_snowfall_cm", "Snowfall Nov-Mar, cm",
                          args.target_year, f"{name}: winter snowfall",
                          figures / f"{key}_winter_snowfall.png")
        plots.risk_vs_peak(table, args.target_year, f"{name}: risk index vs peak flow",
                           figures / f"{key}_risk_vs_peak.png")

        table = table.assign(station=key)
        tables.append(table.reset_index())
        target = table.loc[args.target_year] if args.target_year in table.index else None
        river_cell = discharge.attrs.get("river_cell", (None, None))
        summary.append({
            "station": name,
            "river_cell_lat": river_cell[0],
            "river_cell_lon": river_cell[1],
            f"risk_index_{args.target_year}": None if target is None else round(target["risk_index"], 2),
            f"risk_class_{args.target_year}": None if target is None else target["risk_class"],
            **{k: round(v, 2) for k, v in scores.items()},
        })

    all_tables = pd.concat(tables, ignore_index=True)
    args.out.mkdir(parents=True, exist_ok=True)
    suffix = "_demo" if args.demo else ""
    all_tables.to_csv(args.out / f"risk_table{suffix}.csv", index=False)
    loo_columns = ["station", "year", "peak_discharge", "major_flood", "loo_predicted_peak",
                   "loo_risk_index", "loo_class_low", "loo_class_high", "loo_risk_class"]
    all_tables[loo_columns].to_csv(args.out / f"loo_predictions{suffix}.csv", index=False)
    heat = all_tables.pivot(index="station", columns="year", values="risk_index")
    plots.risk_heatmap(heat, figures / "risk_heatmap.png")

    summary_frame = pd.DataFrame(summary)
    summary_frame.to_csv(args.out / f"summary{suffix}.csv", index=False)
    print()
    print(summary_frame.to_string(index=False))
    print(f"\nFigures saved to {figures}")
    if args.demo:
        print("NOTE: --demo uses FAKE data. Run without --demo for real results.")


if __name__ == "__main__":
    main()

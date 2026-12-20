# Spring flood risk on Kazakhstan's rivers (case study: spring 2024)

In spring 2024 Kazakhstan went through its worst floods in decades. According to
news reports, more than 100,000 people were evacuated across ten or more regions,
with the Zhaiyk (Ural), Esil (Ishim), Tobol and Ilek river basins hit hardest.

This project asks a simple question with open data:

> **How well can historical weather data explain past spring flood risk?**

It downloads daily weather (1991–2024) and river discharge (spring peaks for
1997–2024, 28 seasons) for five river towns,
builds a few physically motivated "flood driver" features, combines them into a
transparent risk index, and checks how well the index ranks past flood years.

**This is an explanatory, historical risk index, not an advance forecast.**
`spring_rain_mm` covers 1 March – 30 April of the flood year itself, so the index
for a spring is only complete once that spring is under way.

## Data (free, no API key)

| What | Source | Notes |
|---|---|---|
| Daily precipitation, rain, snowfall, temperature | [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) | ERA5 reanalysis |
| Daily river discharge (m³/s) | [Open-Meteo Flood API](https://open-meteo.com/en/docs/flood-api) | Copernicus GloFAS v4, ~5 km grid; in this run peak discharge is available for 1997–2024 |

Stations (see `kzflood/stations.py`): Petropavl (Esil), Kostanay (Tobol),
Aktobe (Ilek), Oral (Zhaiyk), Atyrau (Zhaiyk).

**Finding the main river.** GloFAS uses a ~5 km grid, and the cell nearest to a
town is often a small tributary. For each station the code scans a 13×13 grid
(±0.3°, step 0.05°; set in `kzflood/stations.py`) around it, compares mean discharge for 2018–2019, and uses the cell with
the largest flow, which is the main channel. The chosen cell is printed during
the run and saved in `outputs/summary.csv`.

## Method

Snowmelt floods on the steppe rivers get worse when three things come together.
For each "flood year" Y the code computes:

| Feature | Window | Why it matters |
|---|---|---|
| `winter_snowfall_cm` | 1 Nov (Y-1) – 31 Mar (Y) | more snow = more meltwater |
| `autumn_precip_mm` | 1 Sep – 31 Oct (Y-1) | wet soil freezes and cannot absorb meltwater |
| `spring_rain_mm` | 1 Mar – 30 Apr (Y) | rain on melting snow speeds up runoff |
| `peak_discharge` | 1 Mar – 30 Jun (Y) | the outcome: highest daily river flow |

1. **Risk index.** Each driver becomes a z-score against all years; the index is a
   weighted average (snow 0.5, autumn 0.25, spring rain 0.25). No fitting.
2. **Validation.** A "major flood year" is a year whose spring peak is in the top
   10 % for that station. The index is scored with Spearman rank correlation and
   with how many major flood years land in the "high" risk third. For that count
   each year is held out: its z-scores and the low/medium/high boundaries are
   computed from the other years only.
3. **Linear model.** Least-squares regression of peak discharge on the z-scores,
   evaluated with leave-one-out cross-validation so no year predicts itself; the
   z-score mean/std come from the training years only.

## Quick start

```bash
git clone https://github.com/eraamanbek8-ai/kz-flood-risk.git
cd kz-flood-risk
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_analysis.py             # downloads data, writes outputs/
python -m pytest                   # runs the tests
```

Options:

```bash
python run_analysis.py --stations oral atyrau --start-year 1991 --end-year 2024
python run_analysis.py --demo      # FAKE data, to test the pipeline offline
```

Outputs:

* `outputs/figures/<station>_hydrograph_2024.png` – spring 2024 flow vs. other years
* `outputs/figures/<station>_winter_snowfall.png` – snowfall per winter, 2024 highlighted
* `outputs/figures/<station>_risk_vs_peak.png` – risk index vs. peak flow
* `outputs/figures/risk_heatmap.png` – risk index for every station and year
* `outputs/risk_table.csv`, `outputs/summary.csv`
* `outputs/loo_predictions.csv` – one row per station and year, that year held out: predicted peak (empty for years without discharge data, 1991–1996), held-out risk index, class boundaries from the other years and risk class

## Results

Numbers below are from `outputs/summary.csv` and `outputs/risk_table.csv`
(run of `python run_analysis.py` on 20 December 2026, 13×13 river-cell search,
1991–2024 weather, peak discharge for 28 seasons 1997–2024).

| Station | River cell (lat, lon) | Median spring peak, m³/s | Risk index 2024 | Class 2024 | Spearman ρ index vs peak | Spearman ρ LOO model vs peak | Major floods rated "high" |
|---|---|---|---|---|---|---|---|
| Petropavl, Esil | 55.15, 69.30 | 452 | 1.08 | high | 0.59 | 0.39 | 2 of 3 |
| Kostanay, Tobol | 53.30, 63.68 | 31 | 1.64 | high | 0.75 | 0.66 | 3 of 3 |
| Aktobe, Ilek | 50.32, 57.11 | 67 | 0.85 | high | 0.87 | 0.83 | 3 of 3 |
| Oral, Zhaiyk | 50.95, 51.27 | 1151 | 0.54 | high | 0.60 | 0.52 | 3 of 3 |
| Atyrau, Zhaiyk | 47.40, 51.79 | 1088 | 1.59 | high | 0.19 | −0.12 | 3 of 3 |

![Ural River at Oral, spring 2024](outputs/figures/oral_hydrograph_2024.png)

* In 2024 the risk index was **0.54** at Oral and **1.08** at Petropavl, which
  puts 2024 in the **high** class (as at all five stations).
* Across stations, the index ranks spring peaks with Spearman ρ = **0.19 – 0.87**
  (lowest at Atyrau, highest at Aktobe).
* **14 of 15** major flood years were rated "high"; the one miss is Petropavl
  1997 (rated "medium"). For this count the low/medium/high boundaries are
  computed without the year being rated; the class of 2024 above describes the
  history and uses all years.
* The strongest single driver was **winter snowfall**: mean Spearman ρ with peak
  discharge 0.51, against 0.32 for autumn precipitation and 0.18 for spring
  rain. Snowfall was the top driver at Petropavl, Kostanay and Aktobe; at Oral
  and Atyrau autumn precipitation was stronger.
* Kostanay and Aktobe scores rest on cells with very low flow (see
  *Limitations*). The cells for Petropavl and Atyrau lie on the edge of the
  search square.

![Risk index heatmap](outputs/figures/risk_heatmap.png)

## Limitations

* **Reanalysis, not gauges.** GloFAS discharge is modelled, not measured, and the
  ~5 km grid can snap to a tributary instead of the main river. Kazhydromet gauge
  data would be better but is not openly available as an API.
* **Tobol at Kostanay and Ilek at Aktobe are poorly resolved.** Even with the
  13×13 search (±0.3°), the best GloFAS cell near Kostanay has a median spring
  peak of 31 m³/s and the one near Aktobe 67 m³/s (1997–2024), far below what
  these rivers carry in a flood spring. The ~5 km grid does not represent these
  channels well here, and the Tobol is also regulated by upstream reservoirs,
  which the model does not reproduce. The best cells found are kept as they are,
  so the discharge-based scores for these two stations are less reliable.
* **Atyrau ranks poorly.** After moving to the main-river cell, the index vs.
  peak Spearman ρ at Atyrau fell to 0.19 (0.62 in the first run on the nearest
  cell); the spring peak there is barely related to local winter snowfall
  (ρ = 0.09).
* **GloFAS v4 reanalysis ends in July 2022.** Later years come from the
  "seamless" product (forecast runs), so 2023–2024 values are less certain.
* **Missing physics.** Snow water equivalent, soil frost depth, ice jams, dam
  releases (e.g. from reservoirs upstream in Russia) and the speed of the spring
  warm-up are not in the model.
* **Few years.** 28 flood seasons per station (1997–2024) is a small sample, so the
  scores are rough.

## Ideas for next steps

* Add snow depth (hourly `snow_depth` from the same API) and a warm-up rate feature.
* Replace equal weights with a logistic model for "major flood: yes/no".
* Map the risk index across all of northern Kazakhstan on a grid.
* Compare with flood-adaptation scenarios (levees, early warning lead time).

## Project structure

```
kz-flood-risk/
├── kzflood/
│   ├── stations.py     # river towns and coordinates
│   ├── data.py         # Open-Meteo download + CSV cache
│   ├── features.py     # seasonal flood drivers per year
│   ├── risk.py         # risk index, validation, leave-one-out model
│   ├── plots.py        # figures
│   └── synthetic.py    # FAKE data for tests and --demo
├── tests/              # pytest tests (no internet needed)
├── outputs/            # figures and tables
├── run_analysis.py     # main script
└── requirements.txt
```

## Attribution

Weather data by [Open-Meteo.com](https://open-meteo.com/) (Zippenfenig, P. (2023).
Open-Meteo.com Weather API. Zenodo. https://doi.org/10.5281/ZENODO.7970649).
Generated using Copernicus Climate Change Service information. River discharge from
the Copernicus Global Flood Awareness System (GloFAS) via Open-Meteo.

## How this was built

Developed with AI assistance (Claude). Problem choice, design decisions, review of every change and testing were done by me.

## License

MIT – see [LICENSE](LICENSE).

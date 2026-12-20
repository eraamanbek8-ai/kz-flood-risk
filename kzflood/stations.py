"""River towns that were hit hard by the spring 2024 floods.

Coordinates are approximate points on the main river next to each town.
Weather is read at these points.

River discharge is NOT read blindly at these points: GloFAS works on a
~5 km grid, and the nearest cell is often a small tributary instead of the
main river (the first version of this project read 2-6 m3/s for the Esil,
Ilek and Ural, which are rivers carrying hundreds to thousands of m3/s in
spring). ``data.main_river_cell`` therefore scans a small grid around each
point and uses the cell with the largest long-term mean flow, which is the
main channel. The chosen cell is printed and saved in ``outputs/summary.csv``.
"""

from dataclasses import dataclass

# Search square for the main river cell: +-0.3 deg in 0.05 deg steps = 13x13 points
SEARCH_RADIUS_DEG = 0.3
SEARCH_STEP_DEG = 0.05


@dataclass(frozen=True)
class Station:
    key: str
    town: str
    river: str
    latitude: float
    longitude: float


STATIONS = {
    s.key: s
    for s in [
        Station("petropavl", "Petropavl", "Esil (Ishim)", 54.85, 69.10),
        Station("kostanay", "Kostanay", "Tobol", 53.20, 63.58),
        Station("aktobe", "Aktobe", "Ilek", 50.27, 57.11),
        Station("oral", "Oral (Uralsk)", "Zhaiyk (Ural)", 51.20, 51.37),
        Station("atyrau", "Atyrau", "Zhaiyk (Ural)", 47.10, 51.89),
    ]
}

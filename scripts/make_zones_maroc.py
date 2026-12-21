"""Choisit les zones d'étude réelles dans tout le Maroc (data/boundaries/maroc_zones.geojson).

Le pays est découpé en carrés de 2048 m (2 × 2 tuiles). Un carré est retenu s'il contient au
moins ``MIN_BUILDINGS`` bâtiments et un espace vert public de taille utilisable comme cible
(500 m² à 5,2 ha, soit le budget maximal de 5 % d'une tuile). Seules les données OSM
décident : aucun choix manuel de quartier.

Le split se fait par agglomération entière : Rabat-Salé-Témara en test, Agadir en
validation, le reste en entraînement. Aucune ville n'est partagée entre deux splits.

Usage : ``uv run python scripts/make_zones_maroc.py`` (lit l'extrait avec GDAL)
"""

from __future__ import annotations

import re
import unicodedata
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
from scipy.spatial import cKDTree
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[1]
PBF = ROOT / "data" / "raw" / "osm" / "morocco-latest.osm.pbf"
OUT = ROOT / "data" / "boundaries" / "maroc_zones.geojson"
CRS = "EPSG:32629"  # commun à tout le pays : erreur d'échelle < 0,7 % à l'est (docs/maroc.md)
SIDE_M = 2048
MIN_BUILDINGS = 200
PARK_M2 = (500.0, 52_000.0)
SPLIT_RADIUS_M = 25_000  # rayon d'une agglomération tenue hors de l'entraînement
SPLIT_CENTERS = {"test": (-6.836, 34.015), "val": (-9.598, 30.420)}  # Rabat, Agadir (lon, lat)
OUTSIDE = ("Ceuta", "Melilla")  # présentes dans l'extrait, hors du Maroc


def _read(layer: str, where: str, columns: list[str]) -> gpd.GeoDataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # anneaux non fermés signalés par GDAL
        gdf = pyogrio.read_dataframe(PBF, layer=layer, where=where, columns=columns)
    return gdf[gdf.geometry.notna()].to_crs(CRS)


def _cells(gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    points = gdf.geometry.centroid
    return pd.DataFrame(
        {"i": np.floor(points.x / SIDE_M), "j": np.floor(points.y / SIDE_M)}, index=gdf.index
    ).astype(int)


def _slug(name: str) -> str:
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", ascii_name).strip("-")


def main() -> None:
    """Écrit le GeoJSON des zones retenues et affiche un résumé par ville."""
    buildings = _cells(_read("multipolygons", "building IS NOT NULL", ["osm_id"]))
    parks = _read("multipolygons", "leisure IN ('park','garden','playground')", ["other_tags"])
    tags = parks["other_tags"].fillna("")
    closed = tags.str.contains(r'"access"=>"(?:private|no|customers|permit)"')
    paying = tags.str.contains('"fee"=>') & ~tags.str.contains('"fee"=>"no"')
    private = tags.str.contains(r'"garden:type"=>"(?:residential|private)"')
    parks = parks[~closed & ~paying & ~private & parks.area.between(*PARK_M2)]
    table = pd.concat(
        [
            buildings.groupby(["i", "j"]).size().rename("n_buildings"),
            _cells(parks).groupby(["i", "j"]).size().rename("n_parks"),
        ],
        axis=1,
    ).fillna(0)
    table = table[(table["n_buildings"] >= MIN_BUILDINGS) & (table["n_parks"] >= 1)]
    table = table.astype(int).reset_index()
    x, y = (table["i"] + 0.5) * SIDE_M, (table["j"] + 0.5) * SIDE_M

    cities = _read("points", "place='city'", ["name", "other_tags"])
    french = cities["other_tags"].fillna("").str.extract(r'"name:fr"=>"([^"]+)"')[0]
    labels = french.fillna(cities["name"]).to_numpy()
    _, nearest = cKDTree(np.c_[cities.geometry.x, cities.geometry.y]).query(np.c_[x, y])
    table["city"] = labels[nearest]
    table["split"] = "train"
    for split, lonlat in SPLIT_CENTERS.items():
        center = gpd.GeoSeries(gpd.points_from_xy(*[[v] for v in lonlat]), crs=4326).to_crs(CRS)
        distance = np.hypot(x - center.x.iloc[0], y - center.y.iloc[0])
        names = set(table.loc[distance <= SPLIT_RADIUS_M, "city"])
        table.loc[table["city"].isin(names), "split"] = split  # jamais une ville coupée en deux
    table = table[~table["city"].isin(OUTSIDE)].sort_values(["city", "i", "j"])
    rank = table.groupby("city").cumcount().map("{:03d}".format)
    table["name"] = table["city"].map(_slug) + "-" + rank

    squares = [
        box(i * SIDE_M, j * SIDE_M, (i + 1) * SIDE_M, (j + 1) * SIDE_M)
        for i, j in zip(table["i"], table["j"], strict=True)
    ]
    table["xmin"], table["ymin"], table["side_m"] = table["i"] * SIDE_M, table["j"] * SIDE_M, SIDE_M
    columns = ["name", "city", "split", "n_buildings", "n_parks", "xmin", "ymin", "side_m"]
    zones = gpd.GeoDataFrame(table[columns], geometry=squares, crs=CRS)
    zones.to_crs(4326).to_file(OUT, driver="GeoJSON", COORDINATE_PRECISION=8)
    print(zones.groupby(["split", "city"])[["n_parks"]].agg(["size", "sum"]).to_string())
    print(zones.groupby("split").agg(zones=("name", "size"), parcs=("n_parks", "sum")))


if __name__ == "__main__":
    main()

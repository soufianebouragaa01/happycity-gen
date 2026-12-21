"""Zones d'étude réelles et leur split : quartiers nommés ou fichier de zones.

Deux configurations possibles :

* ``data.districts`` + ``data.split`` : quelques quartiers, un GeoJSON chacun (Marrakech) ;
* ``data.zones_file`` : un seul GeoJSON pour des centaines de zones (Maroc), dont chaque
  objet porte ``name``, ``city`` et ``split``.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
from omegaconf import DictConfig
from shapely.geometry import Polygon, box

from happycity.data.osm import load_zone

SPLITS = ("train", "val", "test")


def read_zones_file(path: Path, crs: str) -> gpd.GeoDataFrame:
    """Lit un fichier de zones et le projette ; lève ``ValueError`` s'il est incohérent."""
    gdf = gpd.read_file(path).to_crs(crs)
    missing = {"name", "city", "split"} - set(gdf.columns)
    if missing:
        raise ValueError(f"{path} : propriétés manquantes {sorted(missing)}")
    if gdf["name"].duplicated().any():
        raise ValueError(f"{path} : noms de zones en double")
    if not set(gdf["split"]) <= set(SPLITS):
        raise ValueError(f"{path} : split inconnu")
    return gdf


def zone_splits(cfg: DictConfig) -> dict[str, str]:
    """Zone → split, sans lire les limites des quartiers nommés."""
    if cfg.data.zones_file is not None:
        path = Path(cfg.paths.boundaries_dir) / cfg.data.zones_file
        gdf = read_zones_file(path, str(cfg.data.crs))
        return dict(zip(gdf["name"].astype(str), gdf["split"].astype(str), strict=True))
    return {name: part for part in SPLITS for name in cfg.data.split[part]}


def study_zones(cfg: DictConfig) -> dict[str, tuple[Polygon, str]]:
    """Zone → ``(polygone projeté, split)``."""
    crs = str(cfg.data.crs)
    boundaries = Path(cfg.paths.boundaries_dir)
    if cfg.data.zones_file is not None:
        gdf = read_zones_file(boundaries / cfg.data.zones_file, crs)
        if {"xmin", "ymin", "side_m"} <= set(gdf.columns):
            # Carrés exacts en mètres : l'aller-retour WGS84 du GeoJSON les déforme de
            # quelques millimètres, assez pour exclure les tuiles du bord.
            geoms = [
                box(x, y, x + side, y + side)
                for x, y, side in zip(gdf["xmin"], gdf["ymin"], gdf["side_m"], strict=True)
            ]
        else:
            geoms = list(gdf.geometry)
        return {
            str(n): (geom, str(s))
            for n, geom, s in zip(gdf["name"], geoms, gdf["split"], strict=True)
        }
    splits = zone_splits(cfg)
    zones: dict[str, tuple[Polygon, str]] = {}
    for district in cfg.data.districts:
        if district.boundary_file is None:
            raise ValueError(
                f"{district.name} : aucune limite OSM exploitable ; renseigner boundary_file "
                "(voir docs/boundaries.md)"
            )
        polygon = load_zone(boundaries / district.boundary_file, crs)
        zones[district.name] = (polygon, splits.get(district.name, "unassigned"))
    return zones

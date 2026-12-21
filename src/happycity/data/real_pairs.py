"""Paires avant/après à partir de VRAIS parcs (corpus réel « Maroc »).

Pour une tuile réelle et un parc public existant, entièrement dans la tuile :

* état **avant** : la même tuile sans ce parc (carte, espaces verts comptés, points d'accès).
  Le terrain du parc devient une parcelle de R, la région modifiable ;
* cible **Y** : les pixels du parc réel ;
* conditions : **b** = surface du parc, **a** = A400 exact une fois le parc remis.

Chaque couple (tuile, parc) devient une *tuile virtuelle* ``<tuile>_p<parc>``, enregistrée
comme une tuile ordinaire (raster + contexte d'accès). Les étapes suivantes (jeu de données,
entraînement, évaluation) n'ont donc pas à changer.

Un parc n'est retenu que s'il dessert au moins ``min_new_origins`` habitations qui ne
l'étaient pas sans lui : une pelouse décorative sans effet sur l'accès n'apprend rien.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from omegaconf import DictConfig

from happycity.baselines import greedy_placement, random_placement
from happycity.data.access_context import build_context, metric_params, with_channel
from happycity.data.layers import UrbanLayers
from happycity.data.pairs import _nanmean, _scores, make_problem, stable_seed
from happycity.data.raster import TileRaster, TileSpec, rasterize_tile
from happycity.metrics import evaluate_tile, served_origins, unserved_raster

HIDDEN_RULE = "parc réel caché"


def virtual_tile_id(tile_id: str, green_id: int) -> str:
    """Identifiant de la tuile « sans le parc »."""
    return f"{tile_id}_p{int(green_id)}"


def target_parks(layers: UrbanLayers, spec: TileSpec, data_cfg: DictConfig) -> gpd.GeoDataFrame:
    """Parcs de la tuile utilisables comme cible : taille, entrée, entièrement dedans."""
    cfg = data_cfg.pairs
    tile = spec.geometry
    green = layers.green.iloc[layers.green.sindex.query(tile, predicate="intersects")]
    area = green.geometry.area
    inside = green.geometry.intersection(tile).area / area.where(area > 0, 1.0)
    with_entrance = green["green_id"].isin(layers.entrances["green_id"])
    keep = (
        area.between(float(cfg.park_min_m2), float(cfg.park_max_m2))
        & (inside >= float(cfg.park_min_inside))
        & with_entrance
    )
    return green[keep.to_numpy()]


def hide_park(layers: UrbanLayers, green_id: int) -> UrbanLayers:
    """Couches sans le parc ; son terrain devient une parcelle candidate."""
    park = layers.green[layers.green["green_id"] == green_id]
    next_id = int(layers.candidates["candidate_id"].max()) + 1 if len(layers.candidates) else 0
    hidden = gpd.GeoDataFrame(
        {
            "candidate_id": [next_id],
            "rule": [HIDDEN_RULE],
            "area_m2": [float(park.geometry.area.iloc[0])],
            "osm_id": [str(park["osm_id"].iloc[0])],
        },
        geometry=list(park.geometry),
        crs=layers.crs,
    )
    candidates = pd.concat([layers.candidates, hidden], ignore_index=True)
    return dataclasses.replace(
        layers,
        green=layers.green[layers.green["green_id"] != green_id].reset_index(drop=True),
        entrances=layers.entrances[layers.entrances["green_id"] != green_id].reset_index(drop=True),
        candidates=gpd.GeoDataFrame(candidates, geometry="geometry", crs=layers.crs),
    )


def park_pair(
    layers: UrbanLayers, spec: TileSpec, park: pd.Series, split: str, data_cfg: DictConfig
) -> tuple[dict[str, Any], TileRaster | None, Any, np.ndarray, dict[str, Any] | None]:
    """Paire d'un parc : ligne de métadonnées, tuile virtuelle, contexte, masque, références.

    Une paire exclue garde sa ligne (colonne ``excluded``), sans tuile ni masque.
    """
    params = metric_params(data_cfg)
    res2 = float(data_cfg.tile.m_per_px) ** 2
    gid = int(park["green_id"])
    name = virtual_tile_id(spec.tile_id, gid)
    row: dict[str, Any] = {
        "tile_id": name,
        "base_tile": spec.tile_id,
        "source": spec.source,
        "zone": spec.zone,
        "split": split,
        "green_id": gid,
        "park_osm_id": str(park["osm_id"]),
        "park_name": None if pd.isna(park["name"]) else str(park["name"]),
        "park_kind": str(park["kind"]),
        "park_m2": float(park.geometry.area),
        "solution": 0,
        "kind": "parc réel",
        "method": "parc réel",
    }
    empty = np.zeros((int(data_cfg.tile.size_px),) * 2, dtype=bool)
    without = hide_park(layers, gid)
    vspec = dataclasses.replace(spec, tile_id=name)
    tile = rasterize_tile(without, vspec, data_cfg)
    cand = tile.candidates
    hidden = cand[cand["rule"] == HIDDEN_RULE]
    if hidden.empty or not bool(hidden["adjacent"].iloc[0]):
        return {**row, "excluded": "parc non relié au réseau piéton"}, None, None, empty, None
    mask = tile.candidate_ids == int(hidden["local_id"].iloc[0])
    ctx = build_context(without, tile, data_cfg)
    served = served_origins(ctx, params)
    tile = with_channel(tile, "unserved_origins", unserved_raster(ctx, served))
    before = evaluate_tile(ctx, params=params)
    n_px = int(mask.sum())
    after = evaluate_tile(ctx, mask, params=params, budget_m2=n_px * res2)
    n_new = after.n_served - before.n_served  # habitations gagnées (0 si la tuile est vide)
    problem = make_problem(tile, ctx, params)
    row |= {
        "b_frac": n_px / mask.size,
        "budget_px": n_px,
        "capacity_px": problem.capacity_px,
        "saturated": problem.capacity_px <= n_px,
        "n_origins": len(served),
        "A400_before": before.A400,
        "V_before": before.V,
        "E_before": before.E,
        "n_px": n_px,
        "n_parcels": 1,
        "a_target": after.A400,
        "A400_after": after.A400,
        "V_after": after.V,
        "E_after": after.E,
        "delta_m2": after.delta_green_m2,
        "new_origins": n_new,
        "excluded": "",
    }
    if len(served) < int(data_cfg.raster.min_origins):
        return {**row, "excluded": "trop peu d'origines"}, None, None, empty, None
    if n_new < int(data_cfg.pairs.min_new_origins):
        return {**row, "excluded": "aucune nouvelle habitation desservie"}, None, None, empty, None

    greedy = greedy_placement(problem, n_px)
    rngs = [
        np.random.default_rng(stable_seed(name, "rnd", d))
        for d in range(int(data_cfg.pairs.random_draws))
    ]
    randoms = [_scores("", ctx, random_placement(problem, n_px, r), params, n_px * res2)
               for r in rngs]  # fmt: skip
    base = {k: row[k] for k in ("tile_id", "source", "zone", "split", "b_frac", "budget_px",
                                 "capacity_px", "saturated", "A400_before", "V_before",
                                 "E_before")}  # fmt: skip
    baseline = {**base, **_scores("greedy_", ctx, greedy, params, n_px * res2),
                "greedy_px": greedy.n_px, "real_A400": after.A400}  # fmt: skip
    for key in randoms[0]:
        baseline[f"random_{key}"] = _nanmean([r[key] for r in randoms])
    return row, tile, ctx, mask, baseline

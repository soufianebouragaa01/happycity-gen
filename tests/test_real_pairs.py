"""Paires « vrai parc caché » : état avant sans le parc, cible = le parc, a exact."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import networkx as nx
import numpy as np
import pytest
from omegaconf import DictConfig
from shapely.geometry import Polygon, box

from conftest import X0, Y0, make_features
from happycity.config import load_config
from happycity.data.access_context import build_context, metric_params
from happycity.data.layers import UrbanLayers
from happycity.data.osm import build_layers
from happycity.data.raster import TileSpec, rasterize_tile
from happycity.data.real_pairs import HIDDEN_RULE, hide_park, park_pair, target_parks
from happycity.metrics import evaluate_tile


def b(x: float, y: float, w: float, h: float) -> Polygon:
    return box(X0 + x, Y0 + y, X0 + x + w, Y0 + y + h)


@pytest.fixture(scope="module")
def small() -> DictConfig:
    return load_config(["data=maroc", "paths=maroc", "data.extraction.margin_m=100",
                        "data.raster.min_origins=1"])  # fmt: skip


@pytest.fixture
def scene(small: DictConfig, grid_graph: Callable[..., nx.MultiDiGraph]) -> UrbanLayers:
    """Tuile de 1024 m : un parc utile au centre, un parc isolé, un jardin trop petit."""
    rows = [
        ({"leisure": "park", "name": "Parc central", "osm_id": "way/1"}, b(505, 505, 90, 90)),
        ({"leisure": "garden", "name": "Jardin isolé", "osm_id": "way/2"}, b(905, 905, 60, 60)),
        ({"leisure": "garden", "name": "Mini", "osm_id": "way/3"}, b(105, 905, 15, 15)),
        ({"leisure": "park", "name": "Parc coupé", "osm_id": "way/4"}, b(-40, 505, 90, 90)),
    ]
    rows += [
        ({"building": "apartments", "osm_id": f"way/{10 + k}"}, b(410 + 30 * k, 210, 10, 10))
        for k in range(8)
    ]
    zone = b(0, 0, 1024, 1024)
    return build_layers("scene", zone, make_features(rows), grid_graph(n=11), small.data)


@pytest.fixture
def spec() -> TileSpec:
    return TileSpec("scene_00", "osm", "scene", "train", X0, Y0, 1024.0)


def test_target_parks_filters_size_and_position(
    scene: UrbanLayers, spec: TileSpec, small: DictConfig
) -> None:
    names = set(target_parks(scene, spec, small.data)["name"])
    assert names == {"Parc central", "Jardin isolé"}  # trop petit et à cheval : écartés


def test_hide_park_turns_it_into_an_allowed_parcel(scene: UrbanLayers) -> None:
    gid = int(scene.green.loc[scene.green["name"] == "Parc central", "green_id"].iloc[0])
    without = hide_park(scene, gid)
    assert gid not in set(without.green["green_id"])
    assert gid not in set(without.entrances["green_id"])
    assert list(without.candidates["rule"]) == [HIDDEN_RULE]
    assert len(scene.green) == len(without.green) + 1  # couches d'origine intactes


def test_park_pair_rebuilds_the_real_park(
    scene: UrbanLayers, spec: TileSpec, small: DictConfig
) -> None:
    park = scene.green[scene.green["name"] == "Parc central"].iloc[0]
    row, tile, ctx, mask, baseline = park_pair(scene, spec, park, "train", small.data)
    assert row["excluded"] == ""
    assert tile is not None
    assert baseline is not None
    green = rasterize_tile(scene, spec, small.data).channel("public_green") > 0.5
    rows, cols = np.nonzero(mask)
    assert green[mask].all()  # la cible est le parc réel…
    assert abs(int(mask.sum()) - 90 * 90 / 64) <= 12  # … entier (8 100 m², pixels de 64 m²)
    assert cols.min() >= 505 // 8
    assert cols.max() <= 595 // 8
    assert rows.min() >= (1024 - 595) // 8
    assert rows.max() <= (1024 - 505) // 8
    assert tile.channel("public_green")[mask].max() == 0  # absent de l'état avant
    assert mask.sum() == row["budget_px"] == row["n_px"]
    params = metric_params(small.data)
    assert row["A400_before"] == pytest.approx(evaluate_tile(ctx, params=params).A400)
    assert row["a_target"] == pytest.approx(evaluate_tile(ctx, mask, params=params).A400)
    assert row["a_target"] > row["A400_before"]
    assert row["new_origins"] > 0
    # Le parc remis redonne l'accès de la tuile réelle (même ville, mêmes rues).
    real = build_context(scene, rasterize_tile(scene, spec, small.data), small.data)
    assert row["a_target"] == pytest.approx(evaluate_tile(real, params=params).A400)


def test_useless_park_is_excluded(scene: UrbanLayers, spec: TileSpec, small: DictConfig) -> None:
    park = scene.green[scene.green["name"] == "Jardin isolé"].iloc[0]
    row, tile, _, mask, baseline = park_pair(scene, spec, park, "train", small.data)
    assert row["excluded"] == "aucune nouvelle habitation desservie"
    assert tile is None
    assert baseline is None
    assert not mask.any()


def test_tile_without_houses_is_excluded(
    scene: UrbanLayers, spec: TileSpec, small: DictConfig
) -> None:
    empty = dataclasses.replace(scene, origins=scene.origins.iloc[0:0])
    park = scene.green[scene.green["name"] == "Parc central"].iloc[0]
    row, tile, *_ = park_pair(empty, spec, park, "train", small.data)
    assert row["excluded"] == "trop peu d'origines"
    assert tile is None

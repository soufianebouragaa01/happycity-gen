"""Corpus réel « Maroc » : zones, splits par ville et découpage de l'extrait national."""

from __future__ import annotations

from pathlib import Path

import pytest
from omegaconf import DictConfig
from shapely.geometry import box

from happycity.config import load_config
from happycity.data.pbf import clip_pbf
from happycity.data.pipeline import run_extract, split_of
from happycity.data.rules import green_decision
from happycity.data.zones import read_zones_file, study_zones

# Deux zones voisines ; le bâtiment 12 est à cheval, le 11 seulement dans la première.
# La relation 20 a un membre (14) entièrement hors emprise : il doit être récupéré.
OSM = """<?xml version="1.0" encoding="UTF-8"?>
<osm version="0.6">
<node id="1" lat="31.001" lon="-8.0090"/><node id="2" lat="31.001" lon="-8.0080"/>
<node id="3" lat="31.002" lon="-8.0080"/><node id="4" lat="31.001" lon="-8.0005"/>
<node id="5" lat="31.001" lon="-7.9995"/><node id="6" lat="31.002" lon="-7.9995"/>
<node id="7" lat="31.005" lon="-8.0050"><tag k="barrier" v="gate"/></node>
<node id="8" lat="31.050" lon="-8.0500"/><node id="9" lat="31.051" lon="-8.0500"/>
<node id="10" lat="31.051" lon="-8.0510"/>
<way id="11"><nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="1"/>
<tag k="building" v="yes"/><tag k="name" v="L'&quot;Îlot&quot; &amp; Cie"/></way>
<way id="12"><nd ref="4"/><nd ref="5"/><nd ref="6"/><nd ref="4"/><tag k="building" v="yes"/></way>
<way id="13"><nd ref="1"/><nd ref="4"/><tag k="highway" v="residential"/></way>
<way id="14"><nd ref="8"/><nd ref="9"/><nd ref="10"/><nd ref="8"/></way>
<way id="15"><nd ref="2"/><nd ref="5"/><tag k="highway" v="motorway"/></way>
<relation id="20"><member type="way" ref="11" role="outer"/>
<member type="way" ref="14" role="outer"/>
<tag k="type" v="multipolygon"/><tag k="leisure" v="park"/></relation>
</osm>
"""


@pytest.fixture(scope="module")
def maroc() -> DictConfig:
    return load_config(["data=maroc", "paths=maroc"])


def test_training_selects_on_real_validation() -> None:
    train = load_config(["data=maroc", "paths=maroc", "train=maroc"]).train
    assert train.selection_split == "val"
    assert train.epochs > load_config().train.epochs  # jeu plus petit : plus d'époques


def test_corpus_is_entirely_real(maroc: DictConfig) -> None:
    assert maroc.data.source == "real"
    assert len(study_zones(maroc)) > 300
    marrakech = load_config()
    assert maroc.paths.processed_dir != marrakech.paths.processed_dir
    assert maroc.data.channels == marrakech.data.channels


def test_residential_gardens_are_not_public(maroc: DictConfig) -> None:
    green = maroc.data.green

    def decide(tags: dict[str, str]) -> tuple[bool, str]:
        return green_decision(
            tags, green.include_tags, green.exclude_tags, list(green.exclude_access), True
        )

    assert decide({"leisure": "garden"})[0]
    assert decide({"leisure": "garden", "garden:type": "public"})[0]
    assert decide({"leisure": "garden", "garden:type": "residential"}) == (
        False,
        "tag:garden:type=residential",
    )
    assert "orchard" in green.exclude_tags.landuse  # exclusions d'origine conservées


def test_each_city_belongs_to_a_single_split(maroc: DictConfig) -> None:
    path = Path(maroc.paths.boundaries_dir) / maroc.data.zones_file
    zones = read_zones_file(path, maroc.data.crs)
    assert (zones.groupby("city")["split"].nunique() == 1).all()
    assert set(zones.loc[zones["split"] == "test", "city"]) == {"Rabat", "Salé", "Témara"}
    assert not set(zones["city"]) & {"Ceuta", "Melilla"}


def test_zones_of_different_splits_are_far_apart(maroc: DictConfig) -> None:
    zones = read_zones_file(
        Path(maroc.paths.boundaries_dir) / maroc.data.zones_file, maroc.data.crs
    )
    merged = {s: g.geometry.union_all() for s, g in zones.groupby("split")}
    gap = min(merged["train"].distance(merged[s]) for s in ("val", "test"))
    assert gap >= maroc.data.split.border_buffer_m


def test_zones_are_exact_squares(maroc: DictConfig) -> None:
    from happycity.data.raster import tile_grid

    for polygon, _ in list(study_zones(maroc).values())[:20]:
        assert polygon.area == 2048.0**2
        assert len(tile_grid(polygon, 1024.0, 512.0)) == 9


def test_named_districts_still_work() -> None:
    assert split_of(load_config())["gueliz"] == "test"
    with pytest.raises(ValueError, match="zones inconnues"):
        run_extract(load_config(), ["atlantide"])


def test_clip_pbf_many_zones(tmp_path: Path) -> None:
    osmium = pytest.importorskip("osmium", exc_type=ImportError)
    source = tmp_path / "mini.osm"
    source.write_text(OSM, encoding="utf-8")
    areas = {
        "ouest": box(-8.010, 31.0, -8.0, 31.01),
        "est": box(-8.0, 31.0, -7.990, 31.01),
        "vide": box(-5.0, 34.0, -4.99, 34.01),
    }
    clips = clip_pbf(source, areas, tmp_path / "clips")

    def content(path: Path) -> dict[str, dict[int, dict[str, str]]]:
        found: dict[str, dict[int, dict[str, str]]] = {"n": {}, "w": {}, "r": {}}
        for obj in osmium.FileProcessor(str(path)):
            found[obj.type_str()][obj.id] = dict(obj.tags)
        return found

    west, east = content(clips["ouest"][0]), content(clips["est"][0])
    assert set(west["w"]) == {11, 12, 13, 14, 15}  # 14 : membre hors emprise, récupéré
    assert set(west["r"]) == {20}
    assert west["w"][11]["name"] == 'L\'"Îlot" & Cie'
    assert west["n"][7] == {"barrier": "gate"}
    assert set(east["w"]) == {12, 15}
    assert not east["r"]
    assert set(content(clips["ouest"][1])["w"]) == {13}  # l'autoroute n'est pas piétonne
    assert set(content(clips["ouest"][1])["n"]) == {1, 4}
    assert content(clips["vide"][0]) == {"n": {}, "w": {}, "r": {}}

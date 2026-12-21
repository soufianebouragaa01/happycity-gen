"""Source OSM hors ligne : extrait Geofabrik (.osm.pbf) découpé localement avec pyosmium.

Avantages sur Overpass : instantané daté (reproductible), aucune charge sur les serveurs
publics, pas de saturation. Pour chaque zone, on écrit deux fichiers OSM XML lisibles
par OSMnx :

* ``<zone>.osm`` : objets intersectant l'emprise (+ objets référencés) → couches ;
* ``<zone>_walk.osm`` : uniquement les voies du filtre piéton OSMnx → graphe.
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.sax.saxutils import quoteattr

import requests
from osmnx import _overpass
from shapely import prepared
from shapely.geometry import Point, Polygon

log = logging.getLogger(__name__)

_CLAUSE = re.compile(r'\["([^"]+)"(?:(!?~)"([^"]*)")?\]')


def overpass_filter_predicate(filter_str: str) -> Callable[[Mapping[str, str]], bool]:
    """Traduit un filtre Overpass (``["k"]``, ``["k"~"re"]``, ``["k"!~"re"]``) en prédicat.

    Sémantique Overpass : ``["k"]`` exige la clé ; ``~`` exige la clé et une valeur qui
    correspond à l'expression ; ``!~`` est satisfait si la clé est absente ou ne
    correspond pas.
    """
    clauses = [(k, op, re.compile(v) if op else None) for k, op, v in _CLAUSE.findall(filter_str)]
    if not clauses:
        raise ValueError(f"filtre Overpass illisible : {filter_str!r}")

    def predicate(tags: Mapping[str, str]) -> bool:
        for key, op, regex in clauses:
            value = tags.get(key)
            if not op:
                if value is None:
                    return False
            elif op == "~":
                if value is None or regex is None or not regex.search(value):
                    return False
            elif value is not None and regex is not None and regex.search(value):
                return False
        return True

    return predicate


def network_predicate(network_type: str) -> Callable[[Mapping[str, str]], bool]:
    """Prédicat des voies retenues par OSMnx pour ``network_type`` (ex. ``walk``)."""
    return overpass_filter_predicate(_overpass._get_network_filter(network_type))


def download_pbf(url: str, target: Path, user_agent: str) -> Path:
    """Télécharge l'extrait s'il est absent et note sa date (``<fichier>.json``)."""
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    with requests.get(url, headers={"User-Agent": user_agent}, stream=True, timeout=60) as r:
        r.raise_for_status()
        with partial.open("wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
        info = {"url": url, "last_modified": r.headers.get("Last-Modified")}
    partial.replace(target)
    target.with_suffix(".json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return target


def snapshot_info(pbf: Path) -> dict[str, str | None]:
    """Métadonnées de l'instantané (URL, date) si connues."""
    path = pbf.with_suffix(".json")
    if path.exists():
        return dict(json.loads(path.read_text(encoding="utf-8")))
    return {"url": None, "last_modified": None}


class _AreaIndex:
    """Emprises indexées par une grille lon/lat : test rapide pour des centaines de zones."""

    CELL_DEG = 0.02

    def __init__(self, areas: Mapping[str, Polygon]) -> None:
        self.shapes = {name: prepared.prep(poly) for name, poly in areas.items()}
        self.cells: dict[tuple[int, int], list[str]] = {}
        for name, poly in areas.items():
            xmin, ymin, xmax, ymax = (math.floor(v / self.CELL_DEG) for v in poly.bounds)
            for i in range(xmin, xmax + 1):
                for j in range(ymin, ymax + 1):
                    self.cells.setdefault((i, j), []).append(name)

    def names(self, coords: Iterable[tuple[float, float]]) -> set[str]:
        """Zones contenant au moins un des points."""
        found: set[str] = set()
        for lon, lat in coords:
            key = (math.floor(lon / self.CELL_DEG), math.floor(lat / self.CELL_DEG))
            for name in self.cells.get(key, ()):
                if name not in found and self.shapes[name].contains(Point(lon, lat)):
                    found.add(name)
        return found


@dataclass
class _Way:
    tags: dict[str, str]
    refs: list[int]
    coords: list[tuple[float, float] | None]  # None : nœud absent de l'extrait


def _way(obj: Any) -> _Way:
    return _Way(
        dict(obj.tags),
        [n.ref for n in obj.nodes],
        [(n.lon, n.lat) if n.location.valid() else None for n in obj.nodes],
    )


def _tags_xml(tags: Mapping[str, str]) -> str:
    return "".join(f"<tag k={quoteattr(k)} v={quoteattr(v)}/>" for k, v in tags.items())


def _write_osm(
    path: Path,
    way_ids: Iterable[int],
    ways: Mapping[int, _Way],
    nodes: Mapping[int, tuple[float, float, dict[str, str]]],
    relations: Iterable[str] = (),
) -> None:
    """Écrit un fichier OSM XML complet : nœuds étiquetés, voies, leurs nœuds, relations."""
    ids = sorted(way_ids)
    points = dict(nodes)
    for i in ids:
        for ref, xy in zip(ways[i].refs, ways[i].coords, strict=True):
            if xy is not None and ref not in points:
                points[ref] = (*xy, {})
    with path.open("w", encoding="utf-8") as fh:
        fh.write('<?xml version="1.0" encoding="UTF-8"?>\n<osm version="0.6">\n')
        for ref in sorted(points):
            lon, lat, tags = points[ref]
            fh.write(f'<node id="{ref}" lat="{lat:.7f}" lon="{lon:.7f}">{_tags_xml(tags)}</node>\n')
        for i in ids:
            way = ways[i]
            refs = "".join(
                f'<nd ref="{r}"/>'
                for r, xy in zip(way.refs, way.coords, strict=True)
                if xy is not None
            )
            fh.write(f'<way id="{i}">{refs}{_tags_xml(way.tags)}</way>\n')
        fh.writelines(relations)
        fh.write("</osm>\n")


def clip_pbf(
    pbf: Path,
    areas_wgs84: Mapping[str, Polygon],
    out_dir: Path,
    network_type: str = "walk",
) -> dict[str, tuple[Path, Path]]:
    """Découpe l'extrait pour toutes les zones en deux lectures, quel que soit leur nombre.

    Une voie est retenue si l'un de ses nœuds est dans l'emprise ; une relation
    multipolygone si l'un de ses membres est retenu. La seconde lecture récupère les voies
    membres situées hors emprise, pour que les multipolygones restent complets.

    Returns:
        Zone → ``(fichier objets, fichier réseau piéton)``.
    """
    # Import local : la DLL native d'osmium n'est nécessaire qu'ici (et peut être bloquée
    # par certaines politiques Windows, sans que le reste du module en dépende).
    import osmium

    out_dir.mkdir(parents=True, exist_ok=True)
    walkable = network_predicate(network_type)
    index = _AreaIndex(areas_wgs84)
    ways: dict[int, _Way] = {}
    way_zones: dict[int, set[str]] = {}
    zone_ways: dict[str, set[int]] = {n: set() for n in areas_wgs84}
    zone_nodes: dict[str, dict[int, tuple[float, float, dict[str, str]]]] = {
        n: {} for n in areas_wgs84
    }
    zone_relations: dict[str, list[str]] = {n: [] for n in areas_wgs84}
    zone_members: dict[str, set[int]] = {n: set() for n in areas_wgs84}

    tagged_nodes = osmium.filter.EmptyTagFilter()
    tagged_nodes.enable_for(osmium.osm.NODE)  # les voies sans tag restent (membres de relations)
    objects: Iterable[Any] = (
        osmium.FileProcessor(str(pbf)).with_locations().with_filter(tagged_nodes)
    )
    for obj in objects:
        if obj.is_node():
            if not obj.location.valid():
                continue
            lon, lat = obj.location.lon, obj.location.lat
            for name in index.names([(lon, lat)]):
                zone_nodes[name][obj.id] = (lon, lat, dict(obj.tags))
        elif obj.is_way():
            names = index.names((n.lon, n.lat) for n in obj.nodes if n.location.valid())
            if names:
                ways[obj.id] = _way(obj)
                way_zones[obj.id] = names
                for name in names:
                    zone_ways[name].add(obj.id)
        elif obj.is_relation() and obj.tags.get("type") == "multipolygon":
            members = [(m.ref, m.role) for m in obj.members if m.type == "w"]
            names = set().union(*(way_zones.get(ref, set()) for ref, _ in members))
            if names:
                body = "".join(
                    f'<member type="way" ref="{r}" role={quoteattr(role)}/>' for r, role in members
                )
                xml = f'<relation id="{obj.id}">{body}{_tags_xml(dict(obj.tags))}</relation>\n'
                for name in names:
                    zone_relations[name].append(xml)
                    zone_members[name].update(ref for ref, _ in members)

    missing = set().union(*zone_members.values()) - set(ways) if zone_members else set()
    if missing:
        wanted = osmium.filter.IdFilter(missing)
        no_nodes = osmium.filter.EntityFilter(osmium.osm.WAY)
        second: Iterable[Any] = (
            osmium.FileProcessor(str(pbf))
            .with_locations()
            .with_filter(no_nodes)
            .with_filter(wanted)
        )
        ways.update({obj.id: _way(obj) for obj in second})

    paths = {n: (out_dir / f"{n}.osm", out_dir / f"{n}_walk.osm") for n in areas_wgs84}
    for name, (objects_path, walk_path) in paths.items():
        kept = zone_ways[name]
        complete = kept | (zone_members[name] & set(ways))
        _write_osm(objects_path, complete, ways, zone_nodes[name], zone_relations[name])
        walk = [i for i in kept if "highway" in ways[i].tags and walkable(ways[i].tags)]
        tagged = zone_nodes[name]
        refs = {r for i in walk for r in ways[i].refs}
        _write_osm(walk_path, walk, ways, {r: tagged[r] for r in refs if r in tagged})
    return paths

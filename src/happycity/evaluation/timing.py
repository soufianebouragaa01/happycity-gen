"""Temps de calcul : générateur contre glouton, sur les mêmes problèmes et le même processeur.

Chaque méthode part d'un problème **froid** (rien en cache), comme pour une demande
nouvelle :

* glouton et glouton ciblé : construction du problème (distances réseau, Dijkstra) puis
  placement ;
* glouton stochastique × n : n solutions différentes, l'équivalent non génératif de n
  propositions (même mécanisme que les paires d'entraînement) ;
* générateur : n propositions en un seul passage, projection comprise.

Le chargement du modèle (une fois par session) et la lecture des fichiers ne sont pas
comptés.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from omegaconf import DictConfig

from happycity.baselines import greedy_placement, targeted_greedy_placement
from happycity.data.access_context import metric_params
from happycity.data.pairs import make_problem
from happycity.data.pipeline import context_dir, tiles_dir
from happycity.data.raster import TileRaster
from happycity.evaluation.runner import RunInfo, _inputs
from happycity.metrics import MetricParams, TileAccessContext


def _ms(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> float:
    t0 = time.perf_counter()
    fn(*args, **kwargs)
    return (time.perf_counter() - t0) * 1000


def _greedy(tile: TileRaster, ctx: TileAccessContext, params: MetricParams, budget: int) -> Any:
    return greedy_placement(make_problem(tile, ctx, params), budget)


def _targeted(
    tile: TileRaster, ctx: TileAccessContext, params: MetricParams, budget: int, a: float
) -> Any:
    return targeted_greedy_placement(make_problem(tile, ctx, params), budget, a)


def _stochastic(
    tile: TileRaster, ctx: TileAccessContext, params: MetricParams, budget: int, n: int, k: int
) -> list[Any]:
    problem = make_problem(tile, ctx, params)  # construit une fois, partagé par les n tirages
    rng = np.random.default_rng(0)
    return [greedy_placement(problem, budget, rng=rng, top_k=k) for _ in range(n)]


def _generate(generator: Any, x: np.ndarray, b: float, a: float, budget: int, n: int,
              thr: float, device: str) -> list[np.ndarray]:  # fmt: skip
    import torch

    from happycity.models.inference import propose

    props = propose(generator, x, b, a, budget, n=n, seed=0, threshold=thr)
    if device == "cuda":
        torch.cuda.synchronize()
    return [p.deployed(True) for p in props]


def time_problems(
    cfg: DictConfig,
    problems: pd.DataFrame,
    run: RunInfo,
    *,
    n: int = 3,
    device: str = "cpu",
    top_k: int = 3,
) -> pd.DataFrame:
    """Une ligne par problème : durées (ms) de chaque méthode.

    Args:
        cfg: configuration.
        problems: problèmes d'évaluation (``pair_file``, ``b_frac``, ``budget_px``, ``a_target``).
        run: modèle génératif à chronométrer.
        n: nombre de propositions (générateur) et de solutions (glouton stochastique).
        device: ``cpu`` ou ``cuda``.
        top_k: tirage parmi les ``top_k`` meilleurs ajouts (glouton stochastique).
    """
    from happycity.models.inference import load_checkpoint

    nets, state = load_checkpoint(Path(run.checkpoint), device)
    generator = nets.generator
    thr = float(state["config"]["model"]["threshold"])
    params = metric_params(cfg.data)
    rows: list[dict[str, Any]] = []
    for p in problems.to_dict("records"):
        tile = TileRaster.load(tiles_dir(cfg) / str(p["pair_file"]))
        ctx = TileAccessContext.load(context_dir(cfg) / str(p["pair_file"]))
        x = _inputs(tile)
        budget, b, a = int(p["budget_px"]), float(p["b_frac"]), float(p["a_target"])
        if not rows:  # préchauffage (allocation mémoire, noyaux PyTorch) : non compté
            _generate(generator, x, b, a, budget, n, thr, device)
        rows.append({
            "problem_id": p["problem_id"], "split": p["split"], "b_frac": b,
            "glouton_ms": _ms(_greedy, tile, ctx, params, budget),
            "glouton_cible_ms": _ms(_targeted, tile, ctx, params, budget, a),
            f"glouton_stochastique_x{n}_ms": _ms(_stochastic, tile, ctx, params, budget, n, top_k),
            f"generateur_x{n}_ms": _ms(_generate, generator, x, b, a, budget, n, thr, device),
        })  # fmt: skip
    return pd.DataFrame(rows)


def summarize(times: pd.DataFrame) -> pd.DataFrame:
    """Médiane, moyenne et 90e centile de chaque méthode (ms par problème)."""
    cols = [c for c in times.columns if c.endswith("_ms")]
    return pd.DataFrame({
        "méthode": [c.removesuffix("_ms").replace("_", " ") for c in cols],
        "médiane (ms)": [times[c].median() for c in cols],
        "moyenne (ms)": [times[c].mean() for c in cols],
        "90e centile (ms)": [times[c].quantile(0.9) for c in cols],
    })  # fmt: skip

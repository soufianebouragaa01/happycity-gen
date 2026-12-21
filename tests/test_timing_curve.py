"""Temps de calcul (générateur contre glouton) et courbe de réponse à la cible a."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import pandas as pd
import pytest
from omegaconf import DictConfig, OmegaConf

from happycity.config import load_config
from happycity.evaluation.condition import plot_response_curve, response_curve
from happycity.evaluation.problems import build_problems
from happycity.evaluation.runner import discover_runs
from happycity.evaluation.timing import summarize, time_problems
from happycity.models import build_networks
from happycity.models.inference import save_checkpoint

matplotlib.use("Agg")


@pytest.fixture(scope="module")
def model_cfg(processed: DictConfig) -> DictConfig:
    """Petit modèle C non entraîné, rangé comme les vrais : seed42/C-full-s42."""
    cfg = load_config(["model=C", "model.ngf=8", "model.ndf=8",
                       f"paths.data_dir={processed.paths.data_dir}",
                       f"paths.experiments_dir={processed.paths.experiments_dir}"])  # fmt: skip
    run = Path(cfg.paths.experiments_dir) / "seed42" / "C-full-s42"
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")
    nets = build_networks(cfg.model, 8)
    extra = {"config": OmegaConf.to_container(cfg, resolve=True), "in_channels": 8}
    save_checkpoint(run / "checkpoints" / "best.pt", nets, extra)
    return cfg


def test_timing_measures_every_method(model_cfg: DictConfig) -> None:
    problems = build_problems(model_cfg, ["test_synth"]).head(2)
    run = discover_runs(Path(model_cfg.paths.experiments_dir))[0]
    times = time_problems(model_cfg, problems, run, n=2)
    cols = ["glouton_ms", "glouton_cible_ms", "glouton_stochastique_x2_ms", "generateur_x2_ms"]
    assert list(times.columns[-4:]) == cols
    assert len(times) == 2
    assert (times[cols] > 0).all().all()
    summary = summarize(times)
    assert list(summary["méthode"]) == [c.removesuffix("_ms").replace("_", " ") for c in cols]


def test_response_curve_varies_only_the_target(model_cfg: DictConfig, tmp_path: Path) -> None:
    problems = build_problems(model_cfg, ["test_synth"])
    run = discover_runs(Path(model_cfg.paths.experiments_dir))[0]
    levels = (0.0, 0.5, 1.0)
    curve = response_curve(model_cfg, problems, [run], b_frac=0.03, levels=levels, n_tiles=2)
    if curve.empty:
        pytest.skip("aucune tuile avec un écart de cible suffisant dans le jeu de test")
    for _, g in curve.groupby(["method", "tile_id"]):
        assert list(g["niveau"]) == list(levels)
        assert g["a"].is_monotonic_increasing  # seule la cible change, du bas vers le haut
    greedy = curve[curve["method"] == "glouton ciblé"]
    top = greedy[greedy["niveau"] == 1.0]
    assert (top["A400"] >= top["a"] - 1e-6).all()  # le glouton atteint sa propre valeur
    out = tmp_path / "curve.png"
    plot_response_curve(curve, out, {"C": "C-full-", "glouton ciblé": "glouton ciblé"})
    assert out.stat().st_size > 0
    assert isinstance(curve, pd.DataFrame)

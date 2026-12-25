"""Test de réponse à la condition : le modèle utilise-t-il vraiment la cible a ?

Une faible erreur |â − a| moyenne ne suffit pas : si les cibles testées sont proches de
l'A400 maximal atteignable, un modèle qui **maximise** l'accès en ignorant a tombe juste.
Ce test demande, pour une même tuile et un même budget, deux cibles :

* **basse** : A400 avant + 25 % de l'écart jusqu'au glouton ;
* **haute** : A400 atteint par le glouton.

La **pente** = (A400 obtenu haut − A400 obtenu bas) / (cible haute − cible basse) vaut 1 pour
un modèle qui suit parfaitement a, 0 pour un modèle qui l'ignore. On ne retient que les cas
où l'écart entre les cibles est d'au moins 0,10. Le glouton ciblé sert de référence : ses
ajouts sont des parcelles entières, ce qui limite sa pente.
"""

from __future__ import annotations

import logging
from typing import Any, Literal

import numpy as np
import pandas as pd
from omegaconf import DictConfig

from happycity.baselines import targeted_greedy_placement
from happycity.data.access_context import metric_params
from happycity.data.pairs import make_problem, stable_seed
from happycity.data.pipeline import context_dir, tiles_dir
from happycity.data.raster import TileRaster
from happycity.evaluation.runner import RunInfo, _inputs
from happycity.metrics import TileAccessContext, evaluate_tile

log = logging.getLogger(__name__)

LOW_FRACTION = 0.25
MIN_GAP = 0.10
BUDGETS = (0.02, 0.03)


def condition_response(
    cfg: DictConfig, problems: pd.DataFrame, runs: list[RunInfo], split: str, device: str
) -> pd.DataFrame:
    """Une ligne par (exécution, tuile, budget, cible basse/haute) ; A400 exacts."""
    from happycity.models.inference import load_checkpoint, propose

    params = metric_params(cfg.data)
    cases = (
        problems[(problems["split"] == split) & problems["b_frac"].isin(BUDGETS)]
        .drop_duplicates(["tile_id", "b_frac"])
        .loc[lambda d: d["greedy_A400"] - d["A400_before"] >= MIN_GAP]
    )
    n = int(cfg.eval.n_proposals)
    rows: list[dict[str, Any]] = []
    tiles: dict[str, tuple[TileRaster, TileAccessContext, np.ndarray]] = {}
    for c in cases.to_dict("records"):
        if c["pair_file"] not in tiles:
            tile = TileRaster.load(tiles_dir(cfg) / c["pair_file"])
            ctx = TileAccessContext.load(context_dir(cfg) / c["pair_file"])
            tiles[c["pair_file"]] = (tile, ctx, _inputs(tile))
        tile, ctx, _ = tiles[c["pair_file"]]
        low = c["A400_before"] + LOW_FRACTION * (c["greedy_A400"] - c["A400_before"])
        problem = make_problem(tile, ctx, params)
        for name, a in (("basse", low), ("haute", c["greedy_A400"])):
            ref = targeted_greedy_placement(problem, int(c["budget_px"]), float(a))
            score = evaluate_tile(ctx, ref.mask, params=params).A400
            rows.append({"method": "glouton ciblé", "variant": "", "seed": -1,
                         "tile_id": c["tile_id"], "b_frac": c["b_frac"], "cible": name,
                         "a": a, "A400": score})  # fmt: skip
    for run in runs:
        nets, state = load_checkpoint(run.checkpoint, device)
        thr = float(state["config"]["model"]["threshold"])
        for c in cases.to_dict("records"):
            tile, ctx, x = tiles[c["pair_file"]]
            low = c["A400_before"] + LOW_FRACTION * (c["greedy_A400"] - c["A400_before"])
            for name, a in (("basse", low), ("haute", c["greedy_A400"])):
                z_seed = stable_seed(cfg.eval.seed, c["tile_id"], c["b_frac"])  # même z : bas/haut
                props = propose(nets.generator, x, float(c["b_frac"]), float(a),
                                int(c["budget_px"]), n=n, threshold=thr, seed=z_seed)  # fmt: skip
                a400 = np.mean([evaluate_tile(ctx, p.deployed(run.projection), params=params).A400
                                for p in props])  # fmt: skip
                rows.append({"method": run.name, "variant": run.variant, "seed": run.seed,
                             "tile_id": c["tile_id"], "b_frac": c["b_frac"], "cible": name,
                             "a": a, "A400": float(a400)})  # fmt: skip
        log.info("réponse à la condition : %s", run.name)
    return pd.DataFrame(rows)


def slopes(probe: pd.DataFrame) -> pd.DataFrame:
    """Pente et erreurs par (méthode, tuile, budget)."""
    keys = ["method", "variant", "seed", "tile_id", "b_frac"]
    low = probe[probe["cible"] == "basse"].set_index(keys)
    high = probe[probe["cible"] == "haute"].set_index(keys)
    out = pd.DataFrame({
        "pente": (high["A400"] - low["A400"]) / (high["a"] - low["a"]),
        "err_basse": (low["A400"] - low["a"]).abs(),
        "err_haute": (high["A400"] - high["a"]).abs(),
    }).dropna().reset_index()  # fmt: skip
    return out


def summary(probe: pd.DataFrame) -> pd.DataFrame:
    """Tableau : pente moyenne (± écart-type entre graines), part sans réaction, erreurs."""
    s = slopes(probe)
    s["label"] = np.where(s["variant"] == "", s["method"], s["variant"])
    s = s[s["method"].str.contains("-full-") | (s["variant"] == "")]  # variantes complètes
    per_run = s.groupby(["label", "method"]).agg(
        pente=("pente", "mean"), sans_reaction=("pente", lambda p: float((p < 0.1).mean())),
        err_basse=("err_basse", "mean"), err_haute=("err_haute", "mean"), cas=("pente", "size"),
    ).reset_index()  # fmt: skip
    rows = []
    for label, g in per_run.groupby("label", sort=False):

        def fmt(col: str, digits: int = 2, gg: pd.DataFrame = g) -> str:
            m, sd = gg[col].mean(), gg[col].std(ddof=1)
            return f"{m:.{digits}f}" + (f" ± {sd:.{digits}f}" if len(gg) > 1 else "")

        rows.append({"méthode": label, "graines": len(g) if label != "glouton ciblé" else "—",
                     "cas": int(g["cas"].iloc[0]), "pente (idéal 1)": fmt("pente"),
                     "sans réaction (pente < 0,1)": f"{g['sans_reaction'].mean():.0%}",
                     "|â−a| cible basse": fmt("err_basse", 3),
                     "|â−a| cible haute": fmt("err_haute", 3)})  # fmt: skip
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- courbe de réponse

CURVE_LEVELS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


def response_curve(
    cfg: DictConfig,
    problems: pd.DataFrame,
    runs: list[RunInfo],
    *,
    split: str = "test_synth",
    b_frac: float | None = 0.03,
    n_tiles: int = 40,
    levels: tuple[float, ...] = CURVE_LEVELS,
    device: str = "cpu",
) -> pd.DataFrame:
    """A400 obtenu pour plusieurs cibles a, à tuile et budget fixés (balayage contrôlé).

    Pour chaque tuile, la cible va de l'A400 actuel (niveau 0) à l'A400 du glouton
    (niveau 1). Seule a change : même tuile, même budget, mêmes codes z. On ne garde que
    les tuiles où cet écart vaut au moins ``MIN_GAP``. Une ligne par (méthode, tuile, niveau).
    ``b_frac=None`` : chaque tuile garde son propre budget (corpus « vrais parcs », où b est
    la surface du parc caché).
    """
    from happycity.models.inference import load_checkpoint, propose

    params = metric_params(cfg.data)
    cases = (
        problems[
            (problems["split"] == split)
            & (np.isclose(problems["b_frac"], b_frac) if b_frac is not None else True)
        ]
        .drop_duplicates("tile_id")
        .loc[lambda d: d["greedy_A400"] - d["A400_before"] >= MIN_GAP]
        .sort_values("tile_id")
        .head(n_tiles)
    )
    n = int(cfg.eval.n_proposals)
    data = {}
    for c in cases.to_dict("records"):
        tile = TileRaster.load(tiles_dir(cfg) / c["pair_file"])
        ctx = TileAccessContext.load(context_dir(cfg) / c["pair_file"])
        data[c["tile_id"]] = (tile, ctx, _inputs(tile))

    def target(c: dict[Any, Any], t: float) -> float:
        return float(c["A400_before"] + t * (c["greedy_A400"] - c["A400_before"]))

    rows: list[dict[str, Any]] = []
    for c in cases.to_dict("records"):
        tile, ctx, _ = data[c["tile_id"]]
        problem = make_problem(tile, ctx, params)
        for t in levels:
            ref = targeted_greedy_placement(problem, int(c["budget_px"]), target(c, t))
            rows.append({"method": "glouton ciblé", "variant": "", "seed": -1,
                         "tile_id": c["tile_id"], "niveau": t, "a": target(c, t),
                         "A400": evaluate_tile(ctx, ref.mask, params=params).A400})  # fmt: skip
    for run in runs:
        nets, state = load_checkpoint(run.checkpoint, device)
        thr = float(state["config"]["model"]["threshold"])
        for c in cases.to_dict("records"):
            _, ctx, x = data[c["tile_id"]]
            z_seed = stable_seed(cfg.eval.seed, c["tile_id"], c["b_frac"])  # mêmes z à tout niveau
            for t in levels:
                props = propose(nets.generator, x, float(c["b_frac"]), target(c, t),
                                int(c["budget_px"]), n=n, threshold=thr, seed=z_seed)  # fmt: skip
                a400 = np.mean([evaluate_tile(ctx, p.deployed(True), params=params).A400
                                for p in props])  # fmt: skip
                rows.append({"method": run.name, "variant": run.variant, "seed": run.seed,
                             "tile_id": c["tile_id"], "niveau": t, "a": target(c, t),
                             "A400": float(a400)})  # fmt: skip
        log.info("courbe de réponse : %s", run.name)
    return pd.DataFrame(rows)


def plot_response_curve(
    curve: pd.DataFrame,
    path: Any,
    labels: dict[str, str],
    where: str = "du test synthétique, budget fixé",
    legend_loc: Literal["lower right", "upper left"] = "lower right",
) -> None:
    """A400 obtenu moyen en fonction de la cible a moyenne, par niveau (± écart-type entre graines).

    ``labels`` associe un nom de courbe à un motif de méthode (``"C v2": "C-full-"``).
    """
    import matplotlib.pyplot as plt

    colors = ["#9aa89f", "#2a78d6", "#1d6a48", "#8a5a00", "#eb6834", "#55625b"]
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    lo = float(curve.groupby("niveau")["a"].mean().min()) - 0.06
    ax.plot([lo, 1], [lo, 1], color="#bbbbbb", lw=1, ls="--", label="idéal (obtenu = demandé)")
    ax.set_xlim(lo, 1.0)
    ax.set_ylim(lo, 1.0)
    for (label, pattern), color in zip(labels.items(), colors, strict=False):
        sub = curve[curve["method"].str.startswith(pattern)]
        if sub.empty:
            continue
        per_seed = sub.groupby(["method", "niveau"]).agg(a=("a", "mean"), A400=("A400", "mean"))
        lvl = per_seed.groupby("niveau").agg(a=("a", "mean"), m=("A400", "mean"),
                                             s=("A400", "std"))  # fmt: skip
        dotted = "glouton" in label
        ax.plot(lvl["a"], lvl["m"], color=color, lw=2, label=label,
                ls=":" if dotted else "-", marker="s" if dotted else "o")  # fmt: skip
        if lvl["s"].notna().any():
            ax.fill_between(lvl["a"], lvl["m"] - lvl["s"].fillna(0), lvl["m"] + lvl["s"].fillna(0),
                            color=color, alpha=0.15, lw=0)  # fmt: skip
    ax.set_xlabel("cible a demandée (moyenne par niveau)")
    ax.set_ylabel("A400 obtenu, métrique exacte (moyenne)")
    n_tiles = curve["tile_id"].nunique()
    ax.set_title(f"Réponse à la cible a : {n_tiles} tuiles {where}", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5, loc=legend_loc)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)

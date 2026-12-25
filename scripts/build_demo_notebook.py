"""Construit et exécute ``notebooks/demo.ipynb`` (sorties incluses).

Usage : ``python scripts/build_demo_notebook.py`` depuis la racine du dépôt (corpus Maroc :
``data/maroc/`` et ``experiments_maroc/`` nécessaires). Le notebook n'appelle que
:mod:`happycity.demo`, comme la commande ``happycity demo`` et l'interface Streamlit.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]

CELLS: list[tuple[str, str]] = [
    (
        "md",
        """# HappyCity Gen : démonstration (données réelles du Maroc)

Scénarios d'**espaces verts** sur des tuiles réelles de 1 024 m × 1 024 m (8 m/px), issues
de 42 villes marocaines (OpenStreetMap). Le test porte sur **Rabat, Salé et Témara**, des
villes jamais vues pendant l'entraînement.

Chaque tuile cache **un vrai parc** : son terrain redevient libre, et le modèle doit proposer
où créer un espace vert avec le même **budget b** (la surface du parc), en visant la **cible a**
(l'accès obtenu avec le vrai parc). On compare au vrai parc et au glouton ciblé.

Chaque proposition est chiffrée par le module de métriques **indépendant** :
- **A400** : part des habitations à ≤ 400 m d'un espace vert, en distance **réseau** piéton
  (Dijkstra) ;
- **E** : équité entre secteurs de la tuile, toujours lue **avec** A400 ;
- **V** : couverture végétale.

Ce notebook, la commande `happycity demo` et l'interface Streamlit (`happycity demo --ui`)
appellent les **mêmes fonctions** (`happycity.demo`).""",
    ),
    (
        "code",
        """import os
from pathlib import Path

os.chdir(Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd())
import pandas as pd

from happycity import demo
from happycity.config import load_config

pd.set_option("display.precision", 3)
cfg = load_config(["data=maroc", "paths=maroc", "train=maroc"])
print(demo.DISCLAIMER)""",
    ),
    ("md", "## 1. Tuiles et modèles disponibles"),
    (
        "code",
        """tiles = demo.available_tiles(cfg)
runs = demo.available_runs(cfg)
model = demo.default_run(runs)
print(len(tiles), "tuiles « parc caché » ;", len(runs), "modèles ; modèle par défaut :", model.name)
print(tiles["split"].value_counts().to_dict())
tiles[tiles["split"] == "test"][["tile_id", "park_name", "park_m2", "A400_before", "park_a",
                                 "greedy_park"]].head(10)""",
    ),
    (
        "md",
        """Colonnes : `A400_before` = accès sans le parc ; `park_a` = accès avec le vrai parc (la
cible a) ; `greedy_park` = accès du glouton avec la même surface.""",
    ),
    (
        "md",
        """## 2. Un scénario à Rabat

Budget = surface du parc caché, cible = l'accès obtenu avec le vrai parc. Les références
sont le **vrai parc** et le **glouton ciblé** (non génératif).""",
    ),
    (
        "code",
        """def scenario(tile_id, run=model, a=None, n=3, seed=0):
    row = tiles.set_index("tile_id").loc[tile_id]
    target = float(row["park_a"]) if a is None else a
    return demo.run_scenario(cfg, run, row["pair_file"], float(row["park_b"]), target, n=n,
                             seed=seed, budget_px=int(row["park_px"]), real_park=True)


s = scenario(demo.DEMO_TILE)
demo.plot_scenario(s)
demo.scenario_table(s)""",
    ),
    (
        "md",
        """Le modèle C replace un espace vert qui donne **le même accès que le vrai parc** (environ
93 %, contre 89 % sans parc). Le glouton ciblé atteint davantage, mais à un autre endroit :
les vrais parcs ne sont pas placés pour maximiser l'accès à pied.""",
    ),
    (
        "md",
        """## 3. Une proposition vide

Sur le test, C ne dessine rien dans environ 30 % des cas (moyenne des 3 graines ; 35 % pour
la graine 42 utilisée ici), surtout quand le parc caché dessert
peu de nouvelles habitations. Une carte vide est valide, mais inutile : on la compte à part.
On prend un cas relevé par l'évaluation.""",
    ),
    (
        "code",
        """evaluation = Path(cfg.paths.experiments_dir) / "evaluation"
results = pd.read_parquet(evaluation / "results.parquet")
c = results[(results["method"] == model.name) & (results["target_type"] == "a posteriori")
            & (results["split"] == "test")]
print(f"propositions vides de {model.name} sur le test : {c['empty'].mean():.0%}")
empty_tile = c[c["empty"]].sort_values("tile_id")["tile_id"].iloc[0]
s = scenario(empty_tile)
demo.plot_scenario(s)
demo.scenario_table(s)""",
    ),
    (
        "md",
        """## 4. Pourquoi la projection compte : variante A

Même tuile de Rabat avec le modèle **A**, entraîné sans projection. Sur des données réelles,
la plupart des modèles sans projection apprennent à **ne rien dessiner** pour éviter la
pénalité de violation (A : 75 % de cartes vides sur le test).""",
    ),
    (
        "code",
        """model_a = next(r for r in runs if r.variant == "A" and r.seed == model.seed)
s = scenario(demo.DEMO_TILE, run=model_a)
demo.plot_scenario(s)
demo.scenario_table(s)""",
    ),
    (
        "md",
        """## 5. La cible a pilote-t-elle le résultat ?

On fait varier la cible a sur la même tuile, avec le même budget. Si le modèle utilisait a,
l'A400 obtenu suivrait la diagonale grise, comme le fait (par paliers) le glouton ciblé.""",
    ),
    (
        "code",
        """row = tiles.set_index("tile_id").loc[demo.DEMO_TILE]
lo, hi = float(row["A400_before"]), float(row["greedy_park"])
targets = [lo + k * (hi - lo) / 4 for k in range(5)]
rows = []
for a in targets:
    t = demo.scenario_table(scenario(demo.DEMO_TILE, a=a))
    gen = t[t["option"].str.contains("proposition")]
    rows.append({"cible a": a, "A400 modèle (moyenne)": gen["A400"].mean(),
                 "A400 glouton ciblé": t["A400"].iloc[-1]})
sweep = pd.DataFrame(rows)
ax = sweep.plot(x="cible a", marker="o", figsize=(5, 3.5))
ax.plot([lo, hi], [lo, hi], color="#bbb", lw=1, zorder=0)
ax.set_ylabel("A400 atteint (exact)")
sweep""",
    ),
    (
        "md",
        """**Non.** L'A400 du modèle reste le même quelle que soit la cible ; seul le glouton ciblé
la suit. Cause : chaque tuile n'a qu'un vrai parc caché, donc une seule cible, presque fixée
par la tuile et la surface b. Le modèle apprend à replacer le parc, pas à viser un A400. La
courbe de réponse sur 40 tuiles du test est plate pour A, B et C
(`experiments_maroc/evaluation/figures/response_curve.png`).""",
    ),
    (
        "md",
        """## 6. Résultats d'ensemble (test Rabat-Salé-Témara)

Moyenne ± écart-type sur 3 graines pour A, B et C. La colonne « |â−a| atteignable »
correspond aux cibles « vrai parc ». Détails : `docs/maroc.md`.""",
    ),
    (
        "code",
        """evaluation = Path(cfg.paths.experiments_dir) / "evaluation"
summary = pd.read_csv(evaluation / "summary_test.csv")
summary[["méthode", "graines", "|â−a| atteignable", "vide", "A400 après", "valide",
         "diversité"]]""",
    ),
    (
        "md",
        """**À retenir**
- Seule la **projection** permet d'apprendre sur des données réelles : sans elle, les
  modèles finissent souvent par ne rien dessiner ;
- **C** retrouve l'effet du vrai parc (écart 0,034, contre 0,069 au hasard et 0,055 pour le
  glouton ciblé), mais **s'abstient dans 30 % des cas** ;
- la **cible a est ignorée** (une seule cible par tuile) : c'est la première perspective ;
- ces indicateurs mesurent l'**accès piéton**, pas le bien-être des habitants.""",
    ),
]


def main() -> None:
    """Construit, exécute et écrit le notebook."""
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "name": "python3",
        "display_name": "Python 3",
        "language": "python",
    }
    for kind, text in CELLS:
        cell = (
            nbformat.v4.new_markdown_cell(text) if kind == "md" else nbformat.v4.new_code_cell(text)
        )
        nb.cells.append(cell)
    NotebookClient(
        nb,
        timeout=1800,
        kernel_name="python3",
        resources={"metadata": {"path": str(ROOT / "notebooks")}},
    ).execute()
    out = ROOT / "notebooks" / "demo.ipynb"
    nbformat.write(nb, out)
    # Même style que le reste du dépôt (la CI lance « ruff format --check . »).
    subprocess.run([sys.executable, "-m", "ruff", "format", "-q", str(out)], check=False)
    print("écrit :", out)


if __name__ == "__main__":
    main()

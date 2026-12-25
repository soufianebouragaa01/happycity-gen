# Démonstration : CLI, notebook et interface Streamlit (phase 7)

Les trois points d'entrée appellent **les mêmes fonctions** (`src/happycity/demo.py`). Ils ne
contiennent aucune logique propre, et un test vérifie que l'interface n'importe rien d'autre
de `happycity` que `demo` et la configuration.

La démonstration utilise le **corpus Maroc** (données réelles, 42 villes ; voir
[maroc.md](maroc.md)). Les options `data=maroc paths=maroc train=maroc` le sélectionnent ;
sans elles, on retrouve l'ancienne version Marrakech + villes synthétiques.

| Point d'entrée | Commande | Sortie |
|---|---|---|
| CLI | `happycity demo data=maroc paths=maroc train=maroc [--tile rabat-000_11_p66] [--budget 0.01] [--target 0.93] [--n 3] [--run C-full-s43]` | figure PNG + tableau CSV dans `experiments_maroc/demo/` |
| Interface | `happycity demo --ui data=maroc paths=maroc train=maroc` | navigateur, http://localhost:8501 |
| Notebook | `notebooks/demo.ipynb`, livré **exécuté** ; reconstruction : `python scripts/build_demo_notebook.py` | scénarios commentés |

Prérequis : les données traitées (`data/maroc/processed/`) et au moins un modèle entraîné
(`experiments_maroc/seed<graine>/<exécution>/checkpoints/best.pt`). L'interface demande les
extras `app` (`uv sync --extra app`) ; le notebook, l'extra `notebook`.

## Un scénario

Chaque tuile du corpus Maroc cache **un vrai parc** (tuile virtuelle `<tuile>_p<parc>`). Par
défaut :

- la tuile est `rabat-000_11_p66` (test Rabat-Salé-Témara) ;
- le **budget b** est la surface du parc caché ;
- la **cible a** est l'A400 obtenu avec le vrai parc (interface et notebook ; la CLI prend
  par défaut l'A400 du glouton, à changer avec `--target`).

`demo.run_scenario` renvoie :

- **n propositions** du modèle : sortie projetée pour C, brute pour A, B et C sans
  projection ;
- le **parc réel (caché)**, comme référence ;
- la **référence glouton ciblé** (non générative), qui reçoit aussi a ;
- pour l'état initial et chaque option, les métriques **exactes** du module indépendant :
  A400, ΔA400, **E (toujours avec A400)**, V, surface ajoutée, validité et |â − a|.

L'interface affiche aussi :

- le nom et la surface du parc caché dans la liste des tuiles ;
- un avertissement quand des **propositions sont vides** ;
- la **diversité** des propositions (1 − IoU) ;
- l'avertissement suivant, systématique : *les indicateurs mesurent l'accès piéton à 400 m
  et la végétation, pas le bien-être des habitants ; les propositions ne sont pas des projets
  urbains*.

Un scénario prend moins d'une seconde une fois le modèle chargé.

## Ce que montre la démonstration

1. **Rabat (`rabat-000_11_p66`)** : accès 89 % sans le parc. Les propositions de C donnent
   93 %, comme le vrai parc ; le glouton ciblé atteint 96,5 % avec une parcelle placée ailleurs.
2. **Une proposition vide** : sur certaines tuiles, C ne dessine rien (30 % des cas sur le
   test, en moyenne sur 3 graines). C'est valide mais inutile ; c'est compté à part.
3. **Variante A (sans projection)** : sur la même tuile, A ne dessine rien. Sans projection,
   la plupart des modèles apprennent à rendre des cartes vides pour éviter la pénalité.
4. **Balayage de la cible a : le modèle ignore a.** L'A400 obtenu reste à 93 % quand la cible
   va de 89 % à 100 % ; le glouton ciblé, lui, la suit. Cause : une seule cible par tuile.
   La courbe de réponse sur 40 tuiles du test le confirme
   (`experiments_maroc/evaluation/figures/response_curve.png`).

## Fichiers

- `src/happycity/demo.py` : `available_tiles`, `available_runs`, `default_run`,
  `run_scenario`, `scenario_table`, `diversity`, `plot_scenario`, `DISCLAIMER`, `DEMO_TILE` ;
- `app/streamlit_app.py` : interface ;
- `notebooks/demo.ipynb`, `scripts/build_demo_notebook.py` : notebook ;
- `tests/test_demo.py` : module, CLI, interface (`streamlit.testing`) et règle d'architecture.

# Évaluation : modèles A/B/C, ablations et références

Métriques **exactes** : module indépendant, distances réseau (Dijkstra). E est toujours
lu avec A400. Ces indicateurs mesurent l'accès piéton à 400 m et la végétation ; ils ne
mesurent pas le bonheur des habitants.

Exécutions : A-full-s42, A-full-s43, A-full-s44, B-full-s42, B-full-s43, B-full-s44, C-full-s42, C-full-s43, C-full-s44, C-no_attention-s42, C-no_diversity-s42, C-no_modulation-s42, C-no_projection-s42. 3 propositions par problème (mêmes z pour tous les modèles) ; aléatoire : 10 tirages.

## Problèmes

| split | target_type | atteignable_glouton | problèmes |
|---|---|---|---|
| test | a posteriori | oui | 72 |
| test | inatteignable (+0.10) | non | 28 |
| test | inatteignable (+0.25) | non | 28 |
| test_synth | a posteriori | non | 12 |
| test_synth | a posteriori | oui | 872 |
| test_synth | inatteignable (+0.10) | non | 152 |
| test_synth | inatteignable (+0.25) | non | 152 |

« Atteignable » = atteint par le glouton. Le glouton n'est pas optimal : c'est une
estimation **par le bas** de ce qui est atteignable.

## Test synthétique (rapporté à part)

### Sorties retenues

| méthode | graines | |â−a| global | |â−a| atteignable | |â−a| non atteignable | A400 après | ΔA400 | E après | V après | valide | diversité | E défini | ms / carte |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 3 | 0.075 ± 0.001 | 0.067 ± 0.002 | 0.096 ± 0.008 | 83.2 ± 0.8 % | 35.9 ± 0.8 % | 0.696 ± 0.018 | 2.1 ± 0.1 % | 29.6 ± 7.5 % | 0.148 ± 0.020 | 100% | 1.9 |
| B | 3 | 0.072 ± 0.004 | 0.066 ± 0.006 | 0.089 ± 0.004 | 83.4 ± 1.0 % | 36.1 ± 1.0 % | 0.705 ± 0.006 | 2.2 ± 0.2 % | 31.5 ± 3.6 % | 0.125 ± 0.006 | 100% | 7.2 |
| C | 3 | 0.078 ± 0.010 | 0.072 ± 0.010 | 0.095 ± 0.009 | 82.7 ± 1.9 % | 35.4 ± 1.9 % | 0.703 ± 0.014 | 2.5 ± 0.1 % | 100.0 ± 0.0 % | 0.100 ± 0.032 | 100% | 3.3 |
| C – sans attention | 1 | 0.071 | 0.064 | 0.093 | 83.1 % | 35.8 % | 0.705 | 2.6 % | 100.0 % | 0.097 | 100% | 2.6 |
| C – sans diversité | 1 | 0.085 | 0.085 | 0.086 | 84.3 % | 37.0 % | 0.748 | 2.4 % | 100.0 % | 0.067 | 100% | 3.7 |
| C – sans modulation | 1 | 0.071 | 0.066 | 0.085 | 85.3 % | 38.0 % | 0.725 | 2.7 % | 100.0 % | 0.090 | 100% | 2.9 |
| C – sans projection | 1 | 0.066 | 0.060 | 0.084 | 84.5 % | 37.2 % | 0.703 | 2.4 % | 42.8 % | 0.145 | 100% | 3.6 |
| aléatoire | — | 0.110 | 0.090 | 0.164 | 81.5 % | 34.2 % | 0.610 | 3.7 % | 100.0 % | 0.578 | 100% | — |
| glouton | — | 0.076 | 0.077 | 0.074 | 89.9 % | 42.6 % | 0.789 | 3.2 % | 100.0 % | — | 100% | — |
| glouton ciblé | — | 0.045 | 0.034 | 0.075 | 86.6 % | 39.3 % | 0.734 | 2.8 % | 100.0 % | — | 100% | — |

Moyenne ± écart-type **entre graines** quand il y en a plusieurs. « valide » : dans R, budget respecté, ajouts adjacents au réseau.

### Violations des sorties brutes (avant projection)

| méthode | hors de R | budget dépassé | morceaux détachés | valide | px hors de R (moy.) |
|---|---|---|---|---|---|
| A | 0.111 | 0.004 | 0.652 | 0.296 | 0.182 |
| B | 0.097 | 0.025 | 0.629 | 0.315 | 0.163 |
| C | 0.0 | 0.08 | 0.377 | 0.57 | 0.0 |
| C – sans attention | 0.0 | 0.085 | 0.327 | 0.609 | 0.0 |
| C – sans diversité | 0.0 | 0.099 | 0.753 | 0.231 | 0.0 |
| C – sans modulation | 0.0 | 0.173 | 0.398 | 0.495 | 0.0 |
| C – sans projection | 0.022 | 0.01 | 0.554 | 0.428 | 0.035 |

### Effet de la projection (mêmes propositions, brutes vs projetées)

| méthode | valid (brute) | valid (projetée) | abs_err (brute) | abs_err (projetée) | A400 (brute) | A400 (projetée) | fill (brute) | fill (projetée) |
|---|---|---|---|---|---|---|---|---|
| A | 0.296 | 1.0 | 0.075 | 0.079 | 0.832 | 0.825 | 0.353 | 0.342 |
| B | 0.315 | 1.0 | 0.072 | 0.073 | 0.834 | 0.831 | 0.401 | 0.388 |
| C | 0.57 | 1.0 | 0.076 | 0.078 | 0.83 | 0.827 | 0.524 | 0.506 |
| C – sans attention | 0.609 | 1.0 | 0.07 | 0.071 | 0.833 | 0.831 | 0.566 | 0.549 |
| C – sans diversité | 0.231 | 1.0 | 0.083 | 0.085 | 0.848 | 0.843 | 0.502 | 0.467 |
| C – sans modulation | 0.495 | 1.0 | 0.07 | 0.071 | 0.857 | 0.853 | 0.66 | 0.621 |
| C – sans projection | 0.428 | 1.0 | 0.066 | 0.067 | 0.845 | 0.843 | 0.479 | 0.468 |

### Par budget

| b_frac | abs_err – A | abs_err – B | abs_err – C | abs_err – aléatoire | abs_err – glouton ciblé | A400 – A | A400 – B | A400 – C | A400 – aléatoire | A400 – glouton ciblé |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.01 | 0.091 | 0.097 | 0.104 | 0.141 | 0.058 | 0.791 | 0.774 | 0.772 | 0.718 | 0.83 |
| 0.02 | 0.077 | 0.069 | 0.077 | 0.113 | 0.044 | 0.833 | 0.836 | 0.828 | 0.799 | 0.866 |
| 0.03 | 0.069 | 0.064 | 0.068 | 0.101 | 0.04 | 0.849 | 0.859 | 0.848 | 0.846 | 0.88 |
| 0.05 | 0.063 | 0.059 | 0.065 | 0.085 | 0.038 | 0.854 | 0.866 | 0.855 | 0.892 | 0.887 |

## Test réel : Guéliz (test final)

### Sorties retenues

| méthode | graines | |â−a| global | |â−a| atteignable | |â−a| non atteignable | A400 après | ΔA400 | E après | V après | valide | diversité | E défini | ms / carte |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 3 | 0.089 ± 0.005 | 0.051 ± 0.002 | 0.139 ± 0.014 | 67.3 ± 2.6 % | 14.3 ± 2.6 % | 0.429 ± 0.008 | 2.5 ± 0.1 % | 21.4 ± 12.4 % | 0.158 ± 0.051 | 100% | 2.1 |
| B | 3 | 0.088 ± 0.003 | 0.036 ± 0.003 | 0.154 ± 0.004 | 66.6 ± 0.4 % | 13.6 ± 0.4 % | 0.406 ± 0.006 | 2.5 ± 0.0 % | 17.4 ± 1.2 % | 0.093 ± 0.009 | 100% | 2.5 |
| C | 3 | 0.090 ± 0.004 | 0.034 ± 0.003 | 0.161 ± 0.005 | 65.1 ± 0.7 % | 12.1 ± 0.7 % | 0.397 ± 0.005 | 2.5 ± 0.1 % | 100.0 ± 0.0 % | 0.034 ± 0.027 | 100% | 3.4 |
| C – sans attention | 1 | 0.091 | 0.035 | 0.164 | 64.5 % | 11.5 % | 0.392 | 2.5 % | 100.0 % | 0.046 | 100% | 2.6 |
| C – sans diversité | 1 | 0.099 | 0.044 | 0.168 | 64.0 % | 11.0 % | 0.395 | 2.4 % | 100.0 % | 0.034 | 100% | 3.4 |
| C – sans modulation | 1 | 0.097 | 0.045 | 0.165 | 65.3 % | 12.3 % | 0.399 | 2.5 % | 100.0 % | 0.000 | 100% | 2.7 |
| C – sans projection | 1 | 0.092 | 0.038 | 0.161 | 64.1 % | 11.0 % | 0.400 | 2.6 % | 40.9 % | 0.158 | 100% | 3.6 |
| aléatoire | — | 0.086 | 0.036 | 0.150 | 66.7 % | 13.7 % | 0.420 | 3.4 % | 100.0 % | 0.038 | 100% | — |
| glouton | — | 0.083 | 0.034 | 0.146 | 67.2 % | 14.1 % | 0.424 | 3.4 % | 100.0 % | — | 100% | — |
| glouton ciblé | — | 0.068 | 0.007 | 0.146 | 65.6 % | 12.6 % | 0.408 | 3.1 % | 100.0 % | — | 100% | — |

Moyenne ± écart-type **entre graines** quand il y en a plusieurs. « valide » : dans R, budget respecté, ajouts adjacents au réseau.

### Violations des sorties brutes (avant projection)

| méthode | hors de R | budget dépassé | morceaux détachés | valide | px hors de R (moy.) |
|---|---|---|---|---|---|
| A | 0.674 | 0.0 | 0.365 | 0.214 | 6.06 |
| B | 0.729 | 0.0 | 0.41 | 0.174 | 5.219 |
| C | 0.0 | 0.003 | 0.13 | 0.869 | 0.0 |
| C – sans attention | 0.0 | 0.0 | 0.01 | 0.99 | 0.0 |
| C – sans diversité | 0.0 | 0.0 | 0.271 | 0.729 | 0.0 |
| C – sans modulation | 0.0 | 0.0 | 0.016 | 0.984 | 0.0 |
| C – sans projection | 0.411 | 0.0 | 0.182 | 0.409 | 1.471 |

### Effet de la projection (mêmes propositions, brutes vs projetées)

| méthode | valid (brute) | valid (projetée) | abs_err (brute) | abs_err (projetée) | A400 (brute) | A400 (projetée) | fill (brute) | fill (projetée) |
|---|---|---|---|---|---|---|---|---|
| A | 0.214 | 1.0 | 0.089 | 0.093 | 0.673 | 0.651 | 0.146 | 0.127 |
| B | 0.174 | 1.0 | 0.088 | 0.089 | 0.666 | 0.659 | 0.126 | 0.112 |
| C | 0.869 | 1.0 | 0.089 | 0.09 | 0.652 | 0.651 | 0.135 | 0.134 |
| C – sans attention | 0.99 | 1.0 | 0.091 | 0.091 | 0.645 | 0.645 | 0.122 | 0.122 |
| C – sans diversité | 0.729 | 1.0 | 0.098 | 0.099 | 0.641 | 0.64 | 0.107 | 0.106 |
| C – sans modulation | 0.984 | 1.0 | 0.097 | 0.097 | 0.653 | 0.653 | 0.12 | 0.12 |
| C – sans projection | 0.409 | 1.0 | 0.092 | 0.092 | 0.641 | 0.641 | 0.159 | 0.15 |

### Par budget

| b_frac | abs_err – A | abs_err – B | abs_err – C | abs_err – aléatoire | abs_err – glouton ciblé | A400 – A | A400 – B | A400 – C | A400 – aléatoire | A400 – glouton ciblé |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.01 | 0.092 | 0.086 | 0.091 | 0.085 | 0.067 | 0.66 | 0.654 | 0.647 | 0.66 | 0.652 |
| 0.02 | 0.092 | 0.09 | 0.093 | 0.091 | 0.069 | 0.664 | 0.657 | 0.643 | 0.659 | 0.646 |
| 0.03 | 0.083 | 0.083 | 0.085 | 0.082 | 0.066 | 0.695 | 0.683 | 0.667 | 0.683 | 0.671 |
| 0.05 | 0.091 | 0.093 | 0.089 | 0.087 | 0.069 | 0.673 | 0.67 | 0.647 | 0.666 | 0.656 |

## Réponse à la condition a (test synthétique)

Même tuile, même budget, deux cibles : basse (avant + 25 % de l'écart au glouton) et haute (A400 du glouton). Pente = variation obtenue / variation demandée : 1 si le modèle suit a, 0 s'il l'ignore.

| méthode | graines | cas | pente (idéal 1) | sans réaction (pente < 0,1) | |â−a| cible basse | |â−a| cible haute |
|---|---|---|---|---|---|---|
| A | 3 | 84 | 0.58 ± 0.04 | 21% | 0.127 ± 0.008 | 0.048 ± 0.005 |
| B | 3 | 84 | 0.61 ± 0.17 | 19% | 0.133 ± 0.017 | 0.040 ± 0.007 |
| C | 3 | 84 | 0.67 ± 0.06 | 16% | 0.124 ± 0.013 | 0.040 ± 0.008 |
| glouton ciblé | — | 84 | 0.50 | 8% | 0.159 | 0.002 |

# Évaluation : variantes, ablations et références

Code : `src/happycity/evaluation/`. Commande : `happycity evaluate` (options `--runs` et
`--splits`). Sorties dans `experiments/evaluation/` :

- `results.parquet` : une ligne par proposition ;
- `report.md` : rapport complet, copié dans
  [figures/evaluation_report.md](figures/evaluation_report.md) ;
- `summary_<split>.csv` et `condition_response.csv` ;
- `figures/`.

> **Version 2** (06/12/2026) : modèles entraînés sur les paires à cible variable
> (`docs/baselines_pairs.md`). A, B et C sur 3 graines (42, 43, 44), ablations de C sur la
> graine 42, 13 exécutions de 40 époques sur Kaggle (GPU T4, commit `6ce11a6`). Les modèles
> v1, qui ignoraient la cible a, sont archivés dans `experiments_v1/` et servent de point
> de comparaison sur les **mêmes problèmes**.

## Protocole

**Problèmes (tuile, budget b, cible a)** :

| split | a posteriori (atteignable par le glouton) | a posteriori (non) | inatteignable +0,10 | +0,25 |
|---|---|---|---|---|
| test_synth (rapporté à part) | 872 | 12 | 152 | 152 |
| test : Guéliz (test final) | 72 | 0 | 28 | 28 |

**Types de cible** :

- **a posteriori** : A400 d'une solution connue, max ou intermédiaire, donc atteignable ;
- **inatteignable** : glouton + 0,10 ou + 0,25, plafonné à 1.

« Atteignable par le glouton » est une estimation **par le bas**, puisque le glouton n'est
pas optimal.

**Mesure** : 3 propositions par problème, avec les mêmes z pour tous les modèles. Métriques
**exactes** (Dijkstra) : |â − a|, A400, **E toujours avec A400**, V, validité, diversité
(1 − IoU) et temps d'inférence.

**Sortie retenue** : projetée pour C, brute pour A, B et C sans projection.

**Références** : aléatoire valide (10 tirages), glouton, et **glouton ciblé** (arrêt dès
que A400 ≥ a).

Ces indicateurs mesurent l'accès piéton à 400 m et la végétation. Ils ne mesurent pas le
bien-être des habitants.

## 1. La cible a est maintenant suivie

Test de réponse : pour une même tuile et un même budget (2 et 3 %), on demande une cible
basse (A400 avant + 25 % de l'écart au glouton), puis une cible haute (A400 du glouton), sur
84 cas.

**Pente** = variation d'A400 obtenue / variation demandée : 1 si a est suivie, 0 si elle est
ignorée.

| méthode (3 graines) | pente v1 | **pente v2** | sans réaction v1 → v2 | \|â−a\| cible basse v1 → v2 | \|â−a\| cible haute v2 |
|---|---|---|---|---|---|
| A | −0,01 | **0,58 ± 0,04** | 98 % → 21 % | 0,314 → 0,127 | 0,048 |
| B | 0,01 | **0,61 ± 0,17** | 96 % → 19 % | 0,310 → 0,133 | 0,040 |
| C | 0,01 | **0,67 ± 0,06** | 97 % → 16 % | 0,310 → 0,124 | 0,040 |
| glouton ciblé | 0,50 | 0,50 | 8 % | 0,159 | 0,002 |

![Réponse à la cible, C v1 contre C v2](figures/condition_sweep_v1_v2.png)

Sur la tuile `synth_00545`, avec un budget de 3 % :

- **C v1** donne 99,6 % quelle que soit la cible ;
- **C v2** suit la diagonale ;
- le **glouton ciblé** suit la cible par paliers, car il ajoute des parcelles entières.

## 2. Résultats, test synthétique (A, B, C : 3 graines)

| méthode | \|â−a\| atteignable | \|â−a\| non atteignable | A400 après | E après | valide | diversité |
|---|---|---|---|---|---|---|
| A | 0,067 ± 0,002 | 0,096 ± 0,008 | 83,2 % | 0,70 | 30 ± 8 % | 0,15 |
| B | 0,066 ± 0,006 | 0,089 ± 0,004 | 83,4 % | 0,71 | 32 ± 4 % | 0,13 |
| **C** | 0,072 ± 0,010 | 0,095 ± 0,009 | 82,7 % | 0,70 | **100 %** | 0,10 |
| C sans attention | 0,064 | 0,093 | 83,1 % | 0,71 | 100 % | 0,10 |
| C sans diversité | 0,085 | 0,086 | 84,3 % | 0,75 | 100 % | 0,07 |
| C sans modulation | 0,066 | 0,085 | 85,3 % | 0,73 | 100 % | 0,09 |
| C sans projection | 0,060 | 0,084 | 84,5 % | 0,70 | 43 % | 0,15 |
| aléatoire | 0,090 | 0,164 | 81,5 % | 0,61 | 100 % | 0,58 |
| glouton (maximise) | 0,077 | 0,074 | 89,9 % | 0,79 | 100 % | — |
| glouton ciblé | **0,034** | 0,075 | 86,6 % | 0,73 | 100 % | — |

Sur les mêmes problèmes, les modèles v1 avaient un écart de 0,080 à 0,083 sur les cibles
atteignables.

![|â − a| par méthode](figures/abs_error.png)

## 3. Résultats, test réel Guéliz (A, B, C : 3 graines)

| méthode | \|â−a\| atteignable | \|â−a\| non atteignable | A400 après | E après | valide |
|---|---|---|---|---|---|
| A | 0,051 ± 0,002 | 0,139 | 67,3 % | 0,43 | 21 ± 12 % |
| B | 0,036 ± 0,003 | 0,154 | 66,6 % | 0,41 | 17 ± 1 % |
| C | 0,034 ± 0,003 | 0,161 | 65,1 % | 0,40 | **100 %** |
| aléatoire | 0,036 | 0,150 | 66,7 % | 0,42 | 100 % |
| glouton ciblé | 0,007 | 0,146 | 65,6 % | 0,41 | 100 % |

![Exemple sur Guéliz](figures/example_test.png)

## 4. Constats

1. **La correction des paires a fonctionné.** La pente de réponse à a passe de ≈ 0 à 0,58–0,67
   pour les trois variantes. Les modèles ne restent sans réaction que dans 16 à 21 % des cas,
   contre 96 à 98 % en v1. Sur une cible basse, leur écart (0,12–0,13) est même plus faible
   que celui du glouton ciblé (0,16), dont les ajouts par parcelles entières dépassent la
   cible.
2. **Fidélité à la cible** : sur le test synthétique, les modèles v2 font mieux que la v1 sur
   les mêmes problèmes (0,066–0,072 contre 0,080–0,083). Ils font aussi mieux que
   l'aléatoire (0,090) et que le glouton qui maximise (0,077). Le **glouton ciblé reste la
   meilleure référence** (0,034) : c'est un algorithme exact sur l'objectif, et il sert de
   borne de comparaison.
3. **A, B et C ont une fidélité équivalente** : les écarts sont du niveau de la variabilité
   entre graines (± 0,010 pour C). **FiLM et l'attention n'apportent pas de gain mesurable.**
   Les ablations, sur une seule graine, restent dans la même plage (0,060 à 0,085). La plus
   faible est « sans diversité » (0,085), ce qui suggère que les pertes de diversité
   n'abîment pas la fidélité ; c'est à confirmer avec plus de graines.
4. **La validité vient de la projection.** C et ses ablations projetées sont valides à 100 %.
   En sortie brute, A et B ne le sont qu'à 30 % : ajouts détachés du réseau sur le
   synthétique, hors des parcelles autorisées sur Guéliz. La sortie brute de C est valide à
   57 % (41 % en v1) : l'attention et la restriction à R apprennent en partie les règles.
5. **Diversité** : C passe de 0,04 (v1) à 0,10, car des cibles variées ouvrent plus de
   solutions. C reste moins divers que A (0,15) ; l'arbitrage entre validité et diversité
   demeure.
6. **A400 après** : les modèles atteignent 83 %, contre 90 % pour le glouton qui maximise.
   C'est attendu : ils visent la cible demandée au lieu de maximiser.
7. **Le test réel discrimine peu** (1 à 3 parcelles par tuile, budgets saturés) : l'aléatoire
   y fait comme les modèles. Il confirme la **validité** sur données réelles (C : 100 %).
8. **E se lit avec A400** : les méthodes qui augmentent le plus A400 augmentent aussi E. Aucun
   arbitrage entre accès moyen et équité n'apparaît ici.

## Limites

- Supervision **simulée** : les cibles viennent d'un glouton, pas de projets réels.
- Test réel petit (7 tuiles) et peu discriminant.
- Ablations sur une seule graine.
- A400 doux à l'entraînement (≥ 92 % des cibles à moins d'un point), mais métrique exacte à
  l'évaluation.
- Version 1 (modèles qui ignoraient a) : `experiments_v1/evaluation_phase6/` et
  `experiments_v1/evaluation/`.

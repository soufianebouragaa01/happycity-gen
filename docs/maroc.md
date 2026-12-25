# Corpus 100 % réel « Maroc » (à partir du 16/12/2026)

Suite à la soutenance, l'encadrante demande de remplacer les données synthétiques par des
données réelles, sans se limiter à Marrakech. Configuration : `data=maroc paths=maroc`.
Les sorties vont dans `data/maroc/` ; la version Marrakech + synthétique reste intacte.

## Étape 1 — Zones et extraction

Source : extrait Geofabrik du Maroc du 12/11/2026, déjà utilisé. Le pays est découpé en carrés
de 2048 m (`scripts/make_zones_maroc.py`). Un carré est retenu s'il contient au moins
200 bâtiments et un espace vert public de 500 m² à 5,2 ha. Aucun quartier n'est choisi à la
main. Ceuta et Melilla, présentes dans l'extrait, sont écartées.

| Split | Villes | Zones | Parcs | … avec entrée piétonne | Origines |
|---|---|---|---|---|---|
| train | Marrakech, Casablanca, Fès, Tanger, Oujda… | 314 | 1 987 | 1 475 | 345 664 |
| val | Agadir, Inezgane, Dcheïra, Aït Melloul | 16 | 208 | 190 | 45 619 |
| test | Rabat, Salé, Témara | 26 | 498 | 455 | 28 854 |

- **Parcs** : 500 m² à 5,2 ha, comptés dans la zone après application des règles OSM.
- **Split par ville entière** : aucune ville n'est partagée entre deux splits (testé).
- **Découpage** : `clip_pbf` traite toutes les zones en deux lectures de l'extrait. Sur les
  4 quartiers de Marrakech, il redonne des couches identiques à celles de l'ancienne version.
- **Durée** : environ 13 min pour les 356 zones.

Commandes : `python scripts/make_zones_maroc.py`, puis
`happycity extract data=maroc paths=maroc`.

## Étape 2 — Tuiles et accès actuel

Commandes : `happycity rasterize data=maroc paths=maroc`, puis `happycity access …` (environ
6 min). Chaque zone donne 9 tuiles de 1024 m qui se chevauchent (pas de 512 m).

| Split | Tuiles | Zones | Origines (médiane) | < 30 origines | A400 moyen | A400 médian | E moyen | E indéfini | V moyen |
|---|---|---|---|---|---|---|---|---|---|
| train | 2 826 | 314 | 113 | 651 | 32 % | 18 % | 0,64 | 838 | 2,1 % |
| val | 144 | 16 | 382 | 18 | 53 % | 59 % | 0,51 | 27 | 1,7 % |
| test | 234 | 26 | 172 | 33 | 49 % | 48 % | 0,58 | 54 | 3,2 % |

- Les zones sont des carrés exacts en mètres (`xmin`, `ymin`, `side_m` dans le GeoJSON).
  Le polygone relu depuis WGS84 était déformé de quelques millimètres, ce qui écartait les
  tuiles du bord (924 tuiles au lieu de 3 204). C'est corrigé et testé.
- Distribution de l'A400 avant : 1 483 tuiles entre 0 et 20 %, 522 au-dessus de 80 %. Beaucoup
  de tuiles d'entraînement sont mal desservies, ou peu cartographiées.

![Accès actuel, exemples](figures/maroc_access.png)

## Étape 3 — Paires à partir de vrais parcs

Code : `src/happycity/data/real_pairs.py` ; commande `happycity make-pairs data=maroc
paths=maroc` (7,5 min) ; tests : `tests/test_real_pairs.py`.

Pour chaque tuile et chaque parc public **entièrement dans la tuile** (95 % de sa surface au
moins, de 500 m² à 5,2 ha, avec une entrée piétonne) :

1. **avant** : la tuile sans ce parc. Ses pixels, ses points d'accès et sa couverture verte
   disparaissent, et son terrain devient une parcelle de R ;
2. **cible Y** : les pixels du parc réel ;
3. **b** = surface du parc ; **a** = A400 exact une fois le parc remis (égal à l'A400 de la
   tuile réelle, ce qui est testé).

Chaque couple devient une tuile virtuelle `<tuile>_p<parc>`, enregistrée comme une tuile
ordinaire : le jeu de données, l'entraînement et l'évaluation n'ont pas à changer.

| Split | Paires | Parcs distincts | Tuiles | Surface médiane | A400 avant | a (parc remis) | Habitations gagnées (médiane) |
|---|---|---|---|---|---|---|---|
| train | 1 104 | 554 | 776 | 3 600 m² | 50 % | 66 % | 21 |
| val | 105 | 52 | 66 | 1 880 m² | 67 % | 78 % | 32 |
| test | 149 | 76 | 106 | 3 280 m² | 58 % | 71 % | 14 |

Candidats écartés : 2 528 parcs qui ne desservent **aucune nouvelle habitation** (d'autres
espaces verts couvrent déjà les mêmes maisons), 327 sur des tuiles de moins de 30
habitations, et 148 parcs sans tronçon piéton à 8 m ou moins.

### Les vrais parcs ne sont pas placés pour maximiser l'accès

| Split | Avant | Vrai parc | Placement aléatoire | Glouton (même surface) |
|---|---|---|---|---|
| train | 50 % | 66 % | 66 % | 71 % |
| val | 67 % | 78 % | 80 % | 85 % |
| test | 58 % | 71 % | 72 % | 80 % |

À surface égale, un parc réel améliore l'accès **autant qu'un placement aléatoire** valide,
et moins que le glouton (il fait au moins aussi bien dans 56 % des cas). Le modèle apprend
donc **où les villes marocaines placent réellement leurs parcs**, et la cible a lui indique
l'accès visé. Il n'apprend pas un optimum d'accessibilité : le glouton reste la référence
pour cela.

### Autres constats

- Le jeu est plus petit qu'avant (1 104 paires d'entraînement contre 5 223 en v1 et 12 157
  en v2), mais **entièrement réel**. Les retournements et rotations de l'entraînement le
  multiplient par 8.
- Beaucoup de petits parcs : la surface médiane est de 54 px, 10 % font moins de 11 px.
  L'indicateur A400 ne tient pas compte de la taille : un square de 746 m² peut faire passer
  l'accès de 70 % à 94 % (`sale-002_02_p21`).
- Un même parc peut apparaître dans plusieurs tuiles qui se chevauchent (1 358 paires pour
  682 parcs). Toutes ces tuiles restent dans le même split.

![Paires « vrai parc caché »](figures/maroc_pairs.png)

## Étape 4 — Entraînement sur Kaggle

Jeu compact : `happycity make-dataset data=maroc paths=maroc` (1 min). Il donne
`data/maroc/processed/dataset/{train,val,test}.npz`, soit 1 104, 105 et 149 paires. L'A400
doux de la perte reste fidèle : 93 % des cibles sont à 1 point ou moins de l'A400 exact.
L'archive à téléverser est `data/maroc/happycity_maroc_dataset.zip` (9,5 Mo).

Configuration `train=maroc` : 150 époques (environ 5 200 pas, contre 15 000 en v2) ; le
meilleur checkpoint est choisi sur `val` (Agadir), jamais sur le test.

Procédure :

1. Pousser le code sur la branche `maroc` du dépôt (le notebook clone `REF = "maroc"`).
2. Sur kaggle.com : *Datasets → New Dataset*, téléverser `happycity_maroc_dataset.zip`.
3. Ouvrir `notebooks/kaggle_train.ipynb`, ajouter le dataset dans *Input*, activer
   **GPU T4** et **Internet** dans *Settings*, puis *Run all*.
4. Télécharger `experiments.zip` et le décompresser dans `experiments_maroc/`.

Durée attendue : environ 2 h pour les 13 modèles (68 000 pas, contre 198 000 en 5 h 30 pour la
v2).

**AMP** : sur la GTX 1650 locale, la précision mixte donne des pertes NaN dès le premier pas,
avec les anciennes données comme avec les nouvelles (défaut connu des cartes GTX 16xx). En
local, il faut donc lancer avec `train.amp=false`. Sur Kaggle (T4), l'AMP fonctionnait pour la
v2.

## Jardins privés exclus

Un premier contrôle a montré 1 225 objets `garden:type=residential` (jardins de maisons),
surtout à El Jadida. Ils sont exclus des espaces verts (`green.exclude_tags`).

## Limites

- Les jardins sans `access` ni `garden:type` sont comptés comme publics : certains peuvent
  être privés. Peu de parcs ont un nom (281 sur 2 693).
- 573 parcs n'ont aucun nœud piéton à 15 m ou moins : ils ne peuvent pas servir de cibles.
- 55 zones n'ont aucun parc accessible ; une zone a moins de 30 origines.
- `building=yes` sans autre indice est supposé résidentiel ; cette règle pèse lourd dans
  certaines villes (81 % des bâtiments à Oujda, 73 % à Fès).
- **Bâtiments incomplets** : dans certains quartiers, OSM a les rues mais peu de bâtiments
  (par exemple le nord de `rabat-000`). L'A400 ne porte que sur les bâtiments cartographiés,
  et 702 tuiles ont moins de 30 origines : l'étape 3 doit les écarter.
- Tout le pays est projeté en EPSG:32629 : l'erreur d'échelle reste inférieure à 0,7 %,
  soit moins de 3 m sur 400 m.
- Certains « jardins » sont des pelouses décoratives, par exemple autour du grand stade
  d'Agadir (`agadir-008`) : beaucoup de petits parcs, loin des habitations. L'étape des paires
  doit exiger un gain d'accès pour des habitations.

![Exemples de zones](figures/maroc_zones.png)

## Étape 5 : évaluation (22/12/2026)

Commandes : `happycity evaluate data=maroc paths=maroc train=maroc`, puis `response-curve` et
`timing` avec les mêmes options. Résultats dans `experiments_maroc/evaluation/`
(`report.md`, `figures/`). Splits : val (Agadir) et test (Rabat-Salé-Témara), 732 problèmes
(254 cibles « parc réel », 478 cibles volontairement inatteignables). Métriques exactes.

Test Rabat-Salé-Témara, cibles « parc réel » (3 graines, moyenne) :

| méthode | \|â−a\| | vide | \|â−a\| hors vides | A400 après |
|---|---|---|---|---|
| parc réel (référence) | 0,000 | 0 % | 0,000 | 70,8 % |
| C | 0,034 | 30 % | 0,018 | 68,3 % |
| glouton ciblé | 0,055 | 0 % | 0,055 | 76,3 % |
| aléatoire (même budget) | 0,069 | 0 % | 0,069 | 71,8 % |
| B | 0,093 | 64 % | 0,052 | 62,9 % |
| A | 0,110 | 75 % | 0,052 | 60,6 % |
| C sans projection | 0,131 | 100 % | — | 57,7 % |

Constats, à présenter tels quels :

* **seule la projection permet d'apprendre sur des données réelles** : sans elle (A, B,
  ablation « sans projection »), le modèle finit souvent par ne rien dessiner ;
* C replace le parc avec un A400 proche du vrai parc (écart 0,018 quand il propose
  quelque chose), mieux que le glouton ciblé et l'aléatoire ;
* mais C **s'abstient dans 30 % des cas** (surtout quand le parc ne dessert que peu de
  nouvelles habitations) : une proposition vide est valide mais inutile, d'où la colonne
  « vide » ;
* **la cible a n'est pas suivie** : la courbe de réponse est plate pour A, B et C (A400
  identique de a = avant à a = glouton). Sur ce corpus, a est presque déterminé par la tuile
  et la surface b du parc ; le modèle apprend à replacer le parc, pas à viser un A400 ;
* les ablations attention / diversité / modulation changent peu (±0,005) ;
* temps (CPU, 60 problèmes) : générateur 33 ms pour 3 propositions, glouton ciblé 37 ms.

Ces indicateurs mesurent l'accès piéton, pas le bien-être.

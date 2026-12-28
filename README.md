# Glow Studio : Virtual Makeup Assistant

Projet semestriel 4, sujet 5 (Landmark Tracking), 5e année Génie Informatique DS.

Maquillage virtuel sur webcam ou vidéo : 478 points du visage sont suivis, stabilisés dans le temps,
et les effets restent en place quand la tête bouge, parle et tourne. Les mains, les cheveux et les
objets placés devant le visage ne sont pas maquillés. Tout s'exécute en local, sur CPU.

## Fonctionnalités
**Maquillage** : anti-imperfections, fond de teint, contouring, blush, enlumineur, sourcils, ombre à
paupières (3 styles), paillettes, eye-liner (ailé, classique, épais), mascara/cils (3 styles), rouge à
lèvres (26 teintes ; curseurs mat, brillant, scintillant et épaisseur du contour, couleur du contour
au choix). Palettes et couleurs libres, intensité réglable, 4 looks.

**Compliments** : un mot gentil à chaque maquillage ajouté ou modifié, à chaque sourire, puis toutes
les 5 secondes tant qu'un visage est à l'écran (affichés dans l'interface seulement, jamais sur les
photos ni les vidéos enregistrées). Désactivables dans les réglages.

**Suivi** : jusqu'à 2 visages avec identifiants stables, 5 stabilisateurs comparables en direct
(aucun, EMA, One Euro, tête et forme, flot optique), affichage optionnel des points.

**Logique applicative** : alertes de cadrage, lumière et occlusion ; clignements, sourires et clins
d'œil ; mode mains libres (sourire pour une photo, clin d'œil pour changer de look) ; pose de la
tête ; position du visage image par image (CSV) ; taux de détection et réduction du tremblement ; rapport JSON/CSV.

**Plus** : recherche de teinte de fond de teint (ITA et CIEDE2000), « copier un look » depuis une
photo, comparaison avant/après, photo, enregistrement, export en pleine qualité, tournage de clips
de test avec métadonnées.

## Installation (Python 3.11, Windows)
```
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_models.py
```

## Lancement
```
python app.py
```
Le navigateur s'ouvre sur `http://127.0.0.1:5000` (option `--port` pour changer). Sans interface :
```
python process_video.py entree.mp4 sortie.mp4 --look Evening
```

## Tests
```
python -m pytest -q
```

## Reproduire les évaluations
Résultats du dépôt (images publiques, reconstruites localement) :
```
python scripts/prepare_eval_images.py
python scripts/run_evaluation.py --faces "data/eval/test/*.png" --occluder data/eval/hand.png
```
Les paramètres des filtres ont été réglés sur les deux autres visages :
`python scripts/benchmark_synthetic.py --tune --faces "data/eval/tune/*.png"`.

Résultats sur les vidéos filmées :
Protocole de tournage : `docs/protocole_donnees.md`. Vidéos de test dans `data/raw/test/`.
```
python scripts/annotate.py "data/raw/test/*.mp4" --per-video 8
python scripts/run_evaluation.py --videos "data/raw/test/*.mp4"
```
Le bilan est écrit dans `results/RESULTS.md`, les graphiques dans `results/figures/`.

| Script | Mesure |
|---|---|
| `evaluate_models.py` | MediaPipe contre Haar + LBF sans annotation : détection, constance, temps |
| `benchmark_synthetic.py` | erreur et tremblement de chaque stabilisateur, vérité terrain exacte |
| `evaluate_stability.py` | tremblement et retard sur vos vidéos |
| `evaluate_accuracy.py` | NME sur images annotées, contre Haar + LBF |
| `evaluate_robustness.py` | lumière, flou, bruit, résolution, rotation, occlusion |
| `evaluate_occlusion.py` | maquillage déposé par erreur sur un objet |
| `evaluate_transfer.py` | précision de « copier un look » |
| `evaluate_speed.py` | temps de calcul par étape |

## Structure
| Chemin | Contenu |
|---|---|
| `makeup/` | vision : suivi, filtres, segmentation, effets, gestes, teinte, copie de look |
| `studio/engine.py` | application : sources vidéo, enregistrement, export, rapport |
| `studio/server.py`, `studio/static/` | serveur local et interface web |
| `scripts/` | modèles, annotation, évaluations, diapositives |
| `tests/` | tests sur un visage synthétique (modèle canonique MediaPipe, Apache 2.0) |
| `docs/` | rapport, protocole, consentement, démonstration, soutenance |

## Vie privée
Le serveur n'écoute que sur `127.0.0.1` et refuse les requêtes venant d'autres sites. Aucune image ne
quitte l'ordinateur. Les vidéos filmées et les annotations ne sont pas publiées sur GitHub.

## Modèles et licences
MediaPipe Face Landmarker et segmentation selfie multiclasse (Google, Apache 2.0) ; modèle LBF
(référence de comparaison, fichier publié par GSOC2017/kurnianggoro pour OpenCV) ; les modèles sont
téléchargés, pas versionnés. Images d'évaluation : StyleGAN (NVIDIA, CC BY-NC 4.0) et image d'exemple
MediaPipe (Google), non redistribuées.

## Contributions
| Membre | Contributions |
|---|---|
| À compléter | |
| À compléter | |

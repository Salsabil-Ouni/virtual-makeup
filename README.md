# Virtual Makeup Assistant

Projet semestriel 4, sujet 5 (Landmark Tracking), 5e année Génie Informatique DS.

Maquillage virtuel sur webcam ou vidéo : les effets suivent le visage grâce au
suivi de 478 points (MediaPipe Face Landmarker) et à un filtre One Euro.

## Fonctionnalités
- Webcam ou fichier vidéo, jusqu'à 2 visages avec identifiants stables.
- Fond de teint, contouring, blush, enlumineur, sourcils, ombre à paupières, paillettes, eye-liner, mascara/cils, rouge à lèvres (couleur et intensité réglables).
- Correcteur d'imperfections : détection des petites taches rouges ou sombres et remplissage (inpainting).
- Looks prédéfinis et recommandation selon la carnation estimée (angle ITA).
- Effets atténués sur le côté du visage détourné ; les dents ne sont jamais peintes.
- Comparaison avant/après, capture d'image, enregistrement vidéo.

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
python process_video.py entree.mp4 sortie.mp4 --look Evening
python -m pytest -q
```

## Reproduire les évaluations
Placer les vidéos de développement dans `data/raw/dev/` et les vidéos de test dans `data/raw/test/`.
```
python scripts/evaluate_stability.py "data/raw/test/*.mp4"
python scripts/annotate.py "data/raw/test/*.mp4" --per-video 10
python scripts/evaluate_accuracy.py
```
Les résultats sont écrits dans `results/`. Le rapport est dans `docs/rapport.md`.

## Structure
| Dossier | Contenu |
|---|---|
| `makeup/` | suivi, filtres, effets, looks, carnation |
| `scripts/` | téléchargement des modèles, annotation, évaluation |
| `tests/` | tests sur un visage synthétique (modèle canonique MediaPipe, Apache 2.0) |
| `data/` | vidéos et annotations (non publiées, voir rapport) |

## Contributions
À compléter par le binôme.

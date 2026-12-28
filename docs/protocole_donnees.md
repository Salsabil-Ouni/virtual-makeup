# Protocole de collecte et d'évaluation

## Règles
- Chaque personne filmée signe `consentement.md` avant l'enregistrement. Aucune personne mineure.
- Les vidéos restent sur les machines du binôme ; elles ne sont pas publiées sur GitHub.
- Deux ensembles séparés : **dev** (réglage) et **test** (évaluation seulement). Une vidéo de test
  n'est jamais utilisée pour ajuster un paramètre.

## Clips à filmer (10 à 15 s chacun)
Dans l'application : onglet **Settings**, « Film a test clip ». L'image brute est enregistrée avec un
fichier de description (scénario, date, résolution, images par seconde, ordinateur).

| Scénario | Consigne | dev | test |
|---|---|---|---|
| still face | visage immobile, de face | 1 | 2 |
| turn left and right | rotation lente jusqu'à environ 45° | 1 | 2 |
| tilt and nod | pencher puis hocher la tête | 1 | 1 |
| move closer and farther | de très près à environ 1,5 m | | 1 |
| talk and smile | parler, sourire, ouvrir grand la bouche, cligner | 1 | 2 |
| hand over face | passer la main devant la bouche, les yeux, les joues | 1 | 2 |
| low light | pièce sombre, une seule source de côté | | 2 |
| glasses | avec lunettes | | 1 |
| two faces | deux personnes consentantes | | 1 |
| free movement | usage libre | | 2 |

Varier les personnes (carnations différentes), les fonds et l'éclairage.
Garder en plus **deux clips jamais utilisés** pour répéter la soutenance.

## Évaluation (depuis le dossier du projet, environnement activé, rien d'autre en cours)
```
python scripts/annotate.py "data/raw/test/*.mp4" --per-video 8
python scripts/run_evaluation.py --videos "data/raw/test/*.mp4"
```
L'annotation consiste à cliquer 6 points par image (coins des yeux puis de la bouche), dans l'ordre
affiché. Il faut viser environ 100 images.

**Contrôle des annotations.** Le second membre annote au moins 20 des mêmes images, sans se consulter,
dans un autre fichier ; l'évaluation mesure alors l'écart entre les deux personnes :
```
python scripts/annotate.py "data/raw/test/*.mp4" --per-video 8 --out data/annotations/points_b.json
```

## Analyse des erreurs à rédiger
Pour chaque échec observé (visage perdu, maquillage décalé, maquillage sur un objet, scintillement) :
une capture, le scénario, la cause probable et ce qui pourrait le corriger.

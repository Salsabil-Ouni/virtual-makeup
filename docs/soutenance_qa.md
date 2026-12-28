# Préparation de la soutenance : questions probables

Les deux membres doivent savoir répondre à toutes les questions et ouvrir le fichier correspondant.

## Choix des modèles
**Pourquoi MediaPipe Face Landmarker ?** 478 points, contours denses des lèvres, paupières et
sourcils, exécution sur CPU, mode vidéo, pose de la tête et expressions fournies. Un détecteur à
68 points n'a rien sur les joues ni le front. (`makeup/tracker.py`)

**Pourquoi pas de fine-tuning ?** Le modèle préentraîné fournit les points nécessaires ; nous
n'avons ni les données annotées à 478 points ni un besoin démontré. La comparaison chiffrée
justifie le choix. (cahier des charges, 4.2)

**À quoi sert Haar + LBF ?** De référence classique pour mesurer ce qu'apporte le modèle retenu : sur
les mêmes images, il perd tous les visages en très faible lumière et tremble deux fois plus.
(`scripts/evaluate_models.py`, rapport 6.2)

**Cette comparaison prouve-t-elle que MediaPipe est plus précis ?** Non : sans annotation, chaque modèle
est comparé à lui-même. Elle montre la robustesse et la constance ; la précision vient de la NME sur les
images annotées.

**Pourquoi un second modèle (segmentation) ?** Les points du visage sont prédits même quand le
visage est caché : sans segmentation, le rouge à lèvres est peint sur la main. (`makeup/segmentation.py`)

## Suivi temporel
**Qu'est-ce qui est du « tracking » ici ?** MediaPipe suit la région du visage d'une image à
l'autre ; nous associons les visages par centre le plus proche (identifiant stable), filtrons les
points dans le temps, et déplaçons le masque de peau avec le mouvement estimé entre deux
segmentations.

**Expliquez le filtre One Euro.** Passe-bas dont la fréquence de coupure augmente avec la vitesse :
`cutoff = min_cutoff + beta * vitesse`. Immobile : lissage fort. En mouvement : lissage faible,
donc peu de retard. (`makeup/smoothing.py`)

**Et « head and shape » ?** Chaque image est décomposée en similitude (position, taille, angle) et
forme normalisée. La forme change peu : on la lisse fortement ; le mouvement est peu lissé.

**Et le flot optique ?** Lucas-Kanade propage les points précédents ; vérification aller-retour ;
fusion avec la détection ; réinitialisation si le désaccord est grand (évite la dérive).

**MediaPipe lisse déjà les points, pourquoi un filtre ?** Seulement quand un seul visage est
autorisé ; nous en autorisons deux. Et son lissage, mesuré, donne une erreur près de trois fois plus
grande en mouvement rapide (1,49 % contre 0,49 %). (rapport, 6.1)

**Comment avez-vous choisi les paramètres ?** Sur deux visages de réglage, avec vérité terrain
exacte : minimiser le tremblement à l'arrêt sans que l'erreur d'aucun mouvement dépasse de plus de
5 % celle du détecteur brut. Résultats sur quatre autres visages. (`scripts/benchmark_synthetic.py`)

## Rendu
**Comment le maquillage reste-t-il réaliste ?** Mélange en espace Lab : la chromaticité est
déplacée vers la teinte, la luminance seulement à moitié, donc la texture reste. (`_blend`)

**Pourquoi l'anti-imperfections ne clignote-t-il pas ?** Une tache proche du seuil était détectée une
image sur deux. Le visage est ramené dans un repère fixe par une transformation affine, le score de
chaque pixel est moyenné dans le temps, avec un seuil pour apparaître et un plus bas pour disparaître.
(`acne_remover`)

**Comment évitez-vous de peindre les dents ?** Le polygone intérieur des lèvres est soustrait.

**Tête tournée ?** Le rapport des distances nez-bords atténue le côté caché. (`side_visibility`)

**La segmentation prend 100 à 300 ms, comment est-ce en temps réel ?** Elle tourne dans un fil séparé ;
son dernier masque est déplacé par une transformation de similitude estimée sur les points
rigides. Limite : une main qui arrive n'est prise en compte qu'après ce délai.

## Application
**Logique métier ?** Alertes (pose, distance, lumière, occlusion), événements (clignement, sourire,
clin d'œil, visage perdu), mode mains libres, trajectoire (rapport CSV), indicateur de tremblement, rapport de
session, recherche de teinte, copie de look. (`makeup/insights.py`, `shades.py`, `transfer.py`)

**Comment fonctionne la recherche de teinte ?** Médiane Lab des joues, angle ITA pour la catégorie,
distance CIEDE2000 vers 12 teintes génériques. Sensible à l'éclairage et à la balance des blancs.

## Évaluation
**NME ?** Erreur moyenne des points divisée par la distance entre les coins externes des yeux.

**Que mesure le benchmark synthétique, et que ne mesure-t-il pas ?** L'erreur exacte pour des
mouvements dans le plan et un mouvement de bouche simplifié. Ni rotation 3D, ni vraies expressions :
d'où l'évaluation complémentaire sur nos vidéos annotées.

## Architecture et vie privée
**Pourquoi une interface web en Python ?** Interface moderne, code Python séparé en trois couches :
`makeup/` (vision), `studio/engine.py` (application), `studio/server.py` (web). Le serveur n'écoute
que sur 127.0.0.1 et refuse les requêtes d'autres sites ; aucune image ne quitte l'ordinateur.

## Limites à citer spontanément
Occlusion très rapide, mèches fines, lumière colorée, lunettes épaisses, profil extrême, plusieurs
visages qui se croisent, vitesse sur CPU.

## Contributions
Chaque membre prépare cinq phrases sur ce qu'il a fait lui-même (historique Git à l'appui).

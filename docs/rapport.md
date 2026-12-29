# Glow Studio, assistant de maquillage virtuel : documentation technique

Projet semestriel 4, sujet 5 (Landmark Tracking). Binôme : **Salsabil Ouni** et **[À COMPLÉTER]**

Les résultats chiffrés complets sont dans `results/RESULTS.md`.

## 1. Problématique et objectifs
Essayer un maquillage sans l'appliquer suppose que chaque effet reste collé à la bonne zone pendant
que le visage bouge, parle et tourne. Les objectifs, et la façon de les vérifier :

| Objectif | Vérification |
|---|---|
| Localiser précisément lèvres, yeux, sourcils, joues, front | NME sur images annotées |
| Pas de tremblement ni de retard visible | benchmark à vérité terrain, puis vidéos filmées |
| Ne pas maquiller une main, des cheveux ou un objet | test avec objet de contour connu |
| Fonctionner sur un portable, sans Internet | temps par étape |
| Dépasser l'affichage de points | alertes, gestes, indicateurs, rapport, teinte |

### 1.1 Fonctionnalités
- **Entrées** : webcam ou fichier vidéo (mp4, avi, mov, mkv, webm), jusqu'à deux visages.
- **Maquillage** : 11 effets réglables (teinte, intensité, style), 4 looks, palettes, copie d'un look
  depuis une photo, recherche de teinte de fond de teint.
- **Résultats du suivi affichés** : points du visage et identifiant de chaque personne (sur demande),
  comparaison avant/après, pose de la tête, taux de détection, part du visage cachée, événements.
- **Logique applicative** : alertes, gestes mains libres, rapport de session JSON et CSV.
- **Sorties** : photo, enregistrement, export de la vidéo en pleine résolution.

### 1.2 Scénarios de test
| Scénario | Ce que l'on attend | Couverture à ce jour |
|---|---|---|
| visage immobile | maquillage sans tremblement | filmé et mesuré (6.7) |
| rotation jusqu'à environ 45° | effets en place, côté caché atténué | non mesuré |
| pencher et hocher la tête | effets qui suivent sans retard | non mesuré |
| de très près à environ 1,5 m | effets à l'échelle, alertes de distance | non mesuré |
| parler, sourire, bouche ouverte, cligner | dents et yeux jamais peints | présent dans la démonstration |
| main devant le visage | main non maquillée | démonstration ; mesuré sur image d'essai (6.3) |
| pièce sombre | visage suivi, alerte de lumière | images assombries seulement (6.4) |
| lunettes | montures épargnées autant que possible | présent dans la démonstration |
| deux personnes | deux identifiants stables | présent dans la démonstration |
| usage libre | comportement d'ensemble | présent dans la démonstration |

### 1.3 Faisabilité technique
Tout s'exécute en Python sur un ordinateur portable sans GPU utilisé (i7-11800H), sans connexion une
fois les modèles téléchargés (points du visage 4 Mo, segmentation 16 Mo ; le modèle de comparaison LBF,
56 Mo, ne sert qu'à l'évaluation). Aucun entraînement n'est nécessaire. Les risques identifiés au
départ étaient la vitesse sur CPU (6.6) et les occlusions (6.3).

## 2. État de l'art et choix

### 2.1 Modèles de points faciaux
| Solution | Points | Principe | Atouts | Limites pour ce projet |
|---|---|---|---|---|
| **MediaPipe Face Landmarker** (retenu) | 478 | réseau qui régresse un maillage 3D, attention sur lèvres et yeux [1][2] | contours denses, joues et front couverts, CPU, mode vidéo, pose et expressions | prédit aussi les zones cachées |
| dlib | 68 | ensemble d'arbres de régression [3] | très rapide, classique | aucun point sur les joues ni le front |
| OpenCV Haar + LBF | 68 | caractéristiques binaires locales [4] | très léger | détecteur surtout frontal |
| FAN (face-alignment) | 68 | réseaux en sablier [5] | robuste aux grandes poses | coûteux sans GPU |

Un rendu de maquillage a besoin de contours fermés et denses (lèvre supérieure et inférieure,
paupières) et de zones sans relief (joues, front) : parmi ces solutions, seul le maillage dense les
fournit. **Haar + LBF** est conservé comme référence chiffrée. **Aucun fine-tuning** : les points
nécessaires sont déjà prédits, et nous n'avons ni données annotées à 478 points ni besoin démontré.

La comparaison chiffrée des deux solutions exécutables ici est donnée en 6.2.

### 2.2 Occlusions
Le maillage est complet même quand le visage est caché. Nous ajoutons donc la segmentation selfie
multiclasse de MediaPipe (fond, cheveux, peau du corps, **peau du visage**, vêtements, autres) [6] :
le maquillage n'est déposé que sur la peau du visage (et autour des yeux, des lèvres et des sourcils).

### 2.3 Applications existantes
Les produits commerciaux (ModiFace, Perfect Corp / YouCam) proposent l'essayage en direct, la
recherche de teinte et des finitions mat, satiné, brillant ou scintillant [7]. Ce sont des SDK
fermés. Notre projet reprend ces usages avec des modèles publics, et rend mesurables la stabilité,
l'occlusion et la précision.

## 3. Architecture
```mermaid
flowchart LR
  S[Webcam ou vidéo] --> L[Face Landmarker<br/>478 points, pose, expressions]
  L --> A[Association des visages<br/>identifiants stables]
  A --> F[Filtre temporel]
  S --> G[Segmentation de la peau<br/>fil séparé]
  G --> W[Masque déplacé<br/>avec le visage]
  F --> W
  F --> R[11 effets de maquillage]
  W --> R
  R --> E[Moteur : affichage, gestes,<br/>alertes, export, rapport]
  E --> U[Interface web locale]
```

| Module | Rôle |
|---|---|
| `makeup/tracker.py` | détection, suivi, association par centre le plus proche, pose de la tête |
| `makeup/smoothing.py` | les 5 stabilisateurs |
| `makeup/segmentation.py` | masque de peau asynchrone et son déplacement |
| `makeup/effects.py`, `render.py` | les effets et leur composition |
| `makeup/insights.py` | alertes, gestes, indicateurs, rapport |
| `makeup/shades.py`, `transfer.py` | teinte de peau, copie de look |
| `studio/engine.py`, `server.py`, `static/` | application et interface |

## 4. Méthodes

### 4.1 Stabilisation temporelle
- **EMA** : moyenne exponentielle, référence simple.
- **One Euro** [8] : passe-bas dont la coupure augmente avec la vitesse (normalisée par la taille du
  visage) : fort lissage à l'arrêt, faible en mouvement.
- **Tête et forme** : chaque image est décomposée en similitude (position, taille, angle) et forme
  normalisée, filtrées séparément. La forme change lentement, le mouvement non.
- **Flot optique** : points propagés par Lucas-Kanade [9] avec vérification aller-retour, fusionnés
  avec la détection ; réinitialisation en cas de désaccord.

Les paramètres sont choisis sur deux visages de réglage à vérité terrain exacte : minimiser le
tremblement à l'arrêt sans que l'erreur d'aucun type de mouvement dépasse de plus de 5 % celle des
points bruts. Seuls « tête et forme » et le flot optique respectent cette contrainte (excès maximal
de 3,5 % et 0 %) ; l'EMA et le One Euro la dépassent d'au moins 25 % quelle que soit la combinaison
essayée, et la moins mauvaise est conservée. **Filtre par défaut : tête et forme**, qui réduit le
tremblement à l'arrêt de 0,44 à 0,17 % (réglage), contre 0,38 % pour le flot optique.

### 4.2 Association et perte de suivi
MediaPipe suit la région du visage entre les images. En mode vidéo, il lisse lui-même les points
**seulement lorsqu'un seul visage est autorisé** [12]. Nous en autorisons deux : les points arrivent
bruts, et le lissage est le nôtre (le lissage interne est comparé en 6.1). Les identifiants sont attribués par centre le
plus proche ; une piste est supprimée après 5 images sans détection et son filtre redémarre.

### 4.3 Occlusion en temps réel
La segmentation (0,1 à 0,3 s sur CPU selon la charge) tourne dans un fil séparé. Le dernier masque est replacé
sur l'image courante par la similitude estimée sur des points rigides (coins des yeux, nez, bords du
visage). Le masque suit donc la tête ; un objet qui arrive n'est pris en compte qu'à la segmentation
suivante. En export et en évaluation, la segmentation est synchrone.

### 4.4 Rendu
Masques polygonaux adoucis ; mélange dans l'espace Lab qui déplace la chromaticité vers la teinte et
la luminance partiellement, ce qui conserve la texture ; intérieur de la bouche et yeux exclus ;
effets mat et brillant réglables en modulant la luminance, grains fixes par rapport au visage
(paillettes, scintillant), eye-liner
effilé avec sa pointe, construit sur la paupière ; enlumineur en dégradés gaussiens ; atténuation du côté caché quand la tête tourne.

### 4.5 Anti-imperfections
Écart à une image filtrée par médiane (plus rouge ou plus sombre), petites composantes connexes,
puis inpainting. La recherche se fait dans une copie du visage toujours alignée de la même façon
(transformation affine sur des points rigides) et les taches sont mémorisées d'image en image
(moyenne glissante et double seuil). Il ne distingue pas un bouton d'un grain de beauté.

Le rouge à lèvres est aussi adapté à l'image : sur une webcam sombre ou grisâtre, une teinte peinte
à pleine saturation semble collée et lumineuse. La saturation de la peau et des lèvres est mesurée ;
quand elle est faible, la teinte est atténuée (au plus à 62 %) et refroidie. Sur une image bien
éclairée, rien ne change.

### 4.6 Teinte et copie de look
Médiane Lab des deux joues ; catégorie par l'angle ITA = arctan((L - 50) / b) [10] ; 12 teintes
génériques classées par distance CIEDE2000 [11]. La copie de look extrait la couleur des lèvres,
des paupières et des joues d'une photo ; la photo n'est pas enregistrée.
La teinte de l'éclairage de la photo est d'abord corrigée à partir du blanc des yeux (sans cela,
une photo chaude rendait tout rouge à lèvres orangé). L'ombre à paupières n'est retenue que si la couleur de la paupière s'écarte de celle d'une paupière
nue (seuil mesuré sur les visages d'essai) : auparavant, l'ombre naturelle était prise pour du
maquillage. L'ombre et le blush sont adaptés à la peau de la personne. L'eye-liner n'est pas lu (il
se confond avec les cils et les cheveux) et les bruns très discrets peuvent échapper : l'utilisateur
les active et règle chaque couleur et intensité à côté de la photo.
De même, choisir un look tout prêt affiche les réglages de chacun de ses effets (activation,
couleur, intensité) et un curseur d'intensité globale.

### 4.7 Logique applicative
| Indicateur ou événement | Règle |
|---|---|
| Alertes | tête tournée ou inclinée, trop loin, trop près, image sombre, visage couvert ou perdu |
| Clignement, sourire, clin d'œil | scores d'expression maintenus, avec délai de réarmement |
| Trajectoire | position du nez image par image, dans le rapport CSV |
| Rapport de session | détection, occlusion, comptages, événements datés (JSON, CSV) |

## 5. Données et vie privée
Aucun entraînement : les données servent au réglage et à l'évaluation.

- **Vidéos du binôme** : deux clips « visage immobile » (30 s et 4 s, 1280×720, environ 10 images/s),
  filmés à la webcam avec deux personnes, image terne à dominante froide, jeu de test. L'accord des
  personnes filmées est enregistré avec chaque clip (`consentement.md`). Un troisième clip, utilisé
  pour régler le rendu des lèvres, est exclu des mesures. Protocole complet : `protocole_donnees.md`.
- **Annotations** : prévues (6 points par image, coins des yeux et de la bouche), pas encore réalisées.
- **Visages de réglage et de mesure** : personnes fictives générées par StyleGAN, découpées dans
  l'illustration publiée par NVIDIA (<https://github.com/NVlabs/stylegan>, licence CC BY-NC 4.0).
  Deux visages servent au réglage, quatre autres à la mesure. Vignettes de 256 px agrandies à 768 px,
  de face et bien éclairées : elles ne représentent pas la diversité des poses et des conditions
  réelles, d'où l'évaluation sur nos vidéos.
- **Main (occlusion)** : découpée dans l'image d'exemple `woman_hands.jpg` distribuée par Google avec
  MediaPipe.
- Ces images ne sont pas redistribuées : `python scripts/prepare_eval_images.py` les reconstruit.

Les vidéos et annotations ne sont pas publiées. Le serveur n'écoute qu'en local.

## 6. Résultats
Mesures sur quatre visages de synthèse qui n'ont pas servi au réglage, processeur i7-11800H.
Pour les refaire :
```
python scripts/prepare_eval_images.py
python scripts/run_evaluation.py --faces "data/eval/test/*.png" --occluder data/eval/hand.png
```

### 6.1 Stabilisation, vérité terrain exacte (% de la distance entre les yeux)
| Méthode | Erreur moyenne | Tremblement moyen | Tremblement à l'arrêt | Erreur en mouvement rapide |
|---|---|---|---|---|
| sans filtre | 0,54 | 0,65 | 0,57 | 0,54 |
| EMA | 0,55 | 0,61 | 0,52 | 0,62 |
| One Euro | 0,55 | 0,56 | 0,27 | 0,59 |
| **tête et forme (retenu)** | **0,51** | **0,39** | 0,24 | **0,49** |
| flot optique | 0,51 | 0,49 | 0,43 | 0,50 |
| lissage interne du modèle | 0,90 | 0,54 | **0,02** | 1,49 |

![Tremblement par type de mouvement](../results/figures/benchmark_jitter.png)

**Lecture.** Le filtre retenu réduit le tremblement moyen de 40 % par rapport aux points bruts, avec
une erreur moyenne un peu plus faible. Le lissage interne du modèle est presque immobile sur un
visage fixe, mais son erreur est près de trois fois plus grande en mouvement rapide : un maquillage
qui « glisse » derrière le visage. C'est pourquoi nous ne l'utilisons pas.

Protocole : une image fixe est déplacée par un mouvement connu (immobile, lent, rapide, secousses,
zoom et inclinaison, parole simulée) avec bruit de capteur. **Ce test ne couvre ni la rotation 3D ni
les vraies expressions** : il complète, sans la remplacer, l'évaluation sur vidéos.

### 6.2 Comparaison des modèles
Six points communs (coins des yeux et de la bouche), 2 192 images dégradées ou en mouvement, identiques
pour les deux modèles. Chaque modèle est comparé à sa propre réponse sur l'image nette.

| Modèle | Visage trouvé | Écart (%) | Tremblement (%) | ms / image |
|---|---|---|---|---|
| **MediaPipe Face Landmarker** | **100 %** | **0,43** | **0,62** | **12** |
| Haar + LBF | 99,0 % | 0,80 | 1,30 | 14 |

Haar + LBF ne trouve plus aucun visage en très faible lumière et en manque un sur quatre quand le bas
du visage est caché ; MediaPipe les trouve tous. **Ce test mesure la robustesse et la constance, pas la
précision** : un modèle peut se tromper de façon constante. La précision (NME) demande des images
annotées à la main et n'est pas encore mesurée (6.7).

### 6.3 Occlusion
Un objet de contour connu est collé sur la bouche et une joue ; on compte la part de ses pixels
modifiés par le look « Evening ».

| Objet | Sans gestion | Avec gestion |
|---|---|---|
| carte unie | 19,6 % | 0,1 % |
| main | 12,0 % | 3,4 % |

La main reste le cas difficile : sa couleur est celle de la peau, et près du bord coupé du collage
elle est prise pour le visage. Le seuil de confiance de la segmentation (0,5 à 0,9) a été choisi sur
les visages de réglage : un seuil plus strict supprimait aussi du maquillage légitime.

### 6.4 Robustesse
| Condition | Visage trouvé | Écart des points (%) |
|---|---|---|
| faible lumière / très faible | 100 % | 0,43 / 0,78 |
| surexposition | 100 % | 1,14 |
| flou | 100 % | 0,54 |
| bruit du capteur | 100 % | 0,90 |
| basse résolution | 100 % | 0,27 |
| rotation de 20° | 100 % | 0,84 |
| bas du visage caché | 100 % | 4,38 |

L'écart est mesuré par rapport aux points trouvés sur l'image non dégradée. Le visage caché est le
cas le plus défavorable : les points sont devinés.

### 6.5 Copie de look
Chacune des 26 teintes est appliquée à 4 visages, puis retrouvée depuis l'image maquillée : teinte
exacte dans **31 %** des cas, parmi les trois plus proches dans **50 %** (hasard : 4 % et 12 %). La
couleur extraite reste influencée par la lèvre naturelle et par des teintes voisines : la fonction
donne une couleur proche, pas une référence de produit.

### 6.6 Vitesse (images de 768 px, visage d'environ 470 px, portable peu chargé)
| Étape | Médiane |
|---|---|
| suivi des points | 13 ms |
| maquillage, look Natural | 33 ms |
| maquillage, look Evening (les 11 effets) | 45 ms |
| segmentation (fil séparé, hors boucle) | 116 ms |

Dans l'application, sur des vidéos (aperçu limité à 960 px sur le plus grand côté, en paysage comme en
portrait) : **9 à 14 images par seconde** selon le look. Une vidéo à 30 images par seconde se lit donc
au ralenti dans l'aperçu ; l'export garde la pleine résolution et la vitesse d'origine. Pendant notre
démonstration (deux personnes, enregistrement d'écran en parallèle), l'affichage indique 3 à 4
images par seconde. C'est la principale limite pour le direct.

### 6.7 Stabilité et précision sur nos vidéos
Deux clips « visage immobile » (351 images), un des deux visages suivi, détection : 100 %.
Unités : % de la distance entre les yeux.

| Méthode | Tremblement à l'arrêt | Tremblement moyen | Retard en mouvement |
|---|---|---|---|
| sans filtre | 0,98 | 2,37 | 0,00 |
| EMA | 0,90 | 2,25 | 0,45 |
| One Euro | 0,76 | 2,21 | 0,15 |
| **tête et forme (retenu)** | **0,68** | **2,15** | 0,31 |
| flot optique | 0,72 | 2,20 | 0,16 |

Sur nos images réelles, le filtre retenu réduit le tremblement à l'arrêt de 30 % par rapport aux
points bruts et reste le meilleur, comme sur le benchmark à vérité terrain (6.1). Sans vérité terrain,
le tremblement est mesuré par l'accélération des points et le retard par leur écart aux points bruts.
**La précision (NME) n'est pas mesurée** : elle demande l'annotation manuelle des images
(`scripts/annotate.py` puis `scripts/evaluate_accuracy.py`).

### 6.8 Analyse des erreurs
| Cas observé | Constat | Cause probable | Réponse |
|---|---|---|---|
| rouge à lèvres « fluo » sur webcam terne | peau presque grise (a = 5, b = 1 contre 8 à 27 sur les visages d'essai) | teinte peinte comme sous un éclairage de studio | teinte atténuée selon l'image (corrigé) |
| copie de look qui vire à l'orange | photo à éclairage chaud | la dominante est lue comme du maquillage | correction par le blanc des yeux ; sans effet si yeux fermés ou fort filtre |
| eye-liner et ombre discrète non copiés | absents du look copié | se confondent avec les cils et la paupière nue | à activer à la main |
| main devant le visage | 3,4 % des pixels de la main maquillés (image d'essai) | couleur proche de la peau | limite |
| bas du visage caché | écart des points de 4,38 % (images d'essai) | points devinés | alerte « visage couvert » |
| image bruitée (notre clip) | aucun visage trouvé sur 5 des 10 images avec bruit ajouté | image déjà sombre et granuleuse | filmer avec plus de lumière |
| lenteur à deux personnes | 3 à 4 images/s à l'écran | suivi et rendu en série sur le CPU | limite (8) |

## 7. Difficultés rencontrées et solutions
| Difficulté | Solution |
|---|---|
| Maquillage peint sur une main | segmentation de la peau du visage |
| Segmentation trop lente pour chaque image | fil séparé et masque déplacé avec le suivi |
| Front partiellement couvert | contour relevé, limité par la segmentation |
| Un lissage fort crée un retard | paramètres choisis sur vérité terrain, avec contrainte d'erreur |
| Benchmark rigide favorisant trop le lissage de forme | ajout d'un mouvement de parole |
| Premier réglage fait sur des points déjà lissés par le modèle (un seul visage autorisé) | benchmark aligné sur l'application, nouveau réglage |
| Rendu trop lent dans l'application (plus de 120 ms) | opérations OpenCV natives, flou à coût constant, aperçu en 960 px |
| Enlumineur en bande, cils réguliers | dégradé elliptique, variation aléatoire fixe |
| Anti-imperfections qui clignote (44 % des pixels corrigés changeaient d'état à chaque image) | recherche dans un repère lié au visage, taches mémorisées : 10 % |
| Eye-liner en trait épais et droit | contour effilé construit sur la paupière, avec sa pointe |
| Vidéo de téléphone en portrait : 101 ms par image | aperçu limité sur le plus grand côté : 54 ms |
| Clips d'évaluation filmés à la vitesse du traitement | maquillage suspendu pendant la prise : cadence de la caméra |

## 8. Limites et perspectives
- Une main rapide est maquillée pendant le court délai de segmentation.
- Mèches fines, montures épaisses et profils extrêmes restent difficiles.
- Rendu 2D : ni le relief ni la brillance réelle d'un produit ne sont simulés.
- Les couleurs dépendent de la caméra et de l'éclairage ; les teintes sont génériques.
- L'association par centre peut échouer si deux personnes se croisent.
- MediaPipe en Python sous Windows n'utilise pas le GPU.
- 9 à 14 images par seconde en direct : suivi et rendu se font l'un après
  l'autre sur le CPU ; les exécuter en parallèle est la première amélioration à faire.
- La précision (NME) sur nos vidéos et plusieurs scénarios du tableau 1.2 restent à mesurer.
- Perspectives : exécution GPU ou navigateur (MediaPipe Web), modèle de segmentation plus rapide,
  gamme de teintes d'une marque réelle, étude utilisateur.

## 9. Références
1. Grishchenko et al. *Attention Mesh: High-fidelity Face Mesh Prediction in Real-time*, 2020. <https://arxiv.org/abs/2006.10962>
2. Kartynnik et al. *Real-time Facial Surface Geometry from Monocular Video on Mobile GPUs*, 2019. <https://arxiv.org/abs/1907.06724>
3. Kazemi, Sullivan. *One Millisecond Face Alignment with an Ensemble of Regression Trees*, CVPR 2014.
4. Ren, Cao, Wei, Sun. *Face Alignment at 3000 FPS via Regressing Local Binary Features*, CVPR 2014.
5. Bulat, Tzimiropoulos. *How far are we from solving the 2D & 3D Face Alignment problem?*, ICCV 2017.
6. Google, *Image segmentation guide*. <https://ai.google.dev/edge/mediapipe/solutions/vision/image_segmenter>
7. Perfect Corp, *Makeup AR*. <https://www.perfectcorp.com/consumer/technologies/makeup-ar>
8. Casiez, Roussel, Vogel. *1€ Filter*, CHI 2012. <https://hal.science/hal-00670496>
9. Lucas, Kanade. *An Iterative Image Registration Technique with an Application to Stereo Vision*, IJCAI 1981.
10. Del Bino, Bernerd. *Variations in skin colour and the biological consequences of ultraviolet radiation exposure*, British Journal of Dermatology, 2013.
11. Sharma, Wu, Dalal. *The CIEDE2000 Color-Difference Formula*, Color Research & Application, 2005.
12. Google, *Face landmark detection guide*. <https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker>

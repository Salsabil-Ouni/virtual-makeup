# Glow Studio, assistant de maquillage virtuel : documentation technique

Projet semestriel 4, sujet 5 (Landmark Tracking). Binôme : **[À COMPLÉTER]**

> Les passages **[À COMPLÉTER]** dépendent de vos vidéos et de vos mesures. Les résultats chiffrés
> complets sont générés dans `results/RESULTS.md`.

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
La segmentation (0,12 à 0,25 s sur CPU selon la charge) tourne dans un fil séparé. Le dernier masque est replacé
sur l'image courante par la similitude estimée sur des points rigides (coins des yeux, nez, bords du
visage). Le masque suit donc la tête ; un objet qui arrive n'est pris en compte qu'à la segmentation
suivante. En export et en évaluation, la segmentation est synchrone.

### 4.4 Rendu
Masques polygonaux adoucis ; mélange dans l'espace Lab qui déplace la chromaticité vers la teinte et
la luminance partiellement, ce qui conserve la texture ; intérieur de la bouche et yeux exclus ;
effets mat et brillant réglables en modulant la luminance, grains fixes par rapport au visage
(paillettes, scintillant), contour des lèvres d'épaisseur et de couleur réglables ; eye-liner
effilé avec sa pointe, construit sur la paupière ; enlumineur en dégradés gaussiens ; atténuation du côté caché quand la tête tourne.

### 4.5 Anti-imperfections
Écart à une image filtrée par médiane (plus rouge ou plus sombre), petites composantes connexes,
puis inpainting. La recherche se fait dans une copie du visage toujours alignée de la même façon
(transformation affine sur des points rigides) et les taches sont mémorisées d'image en image
(moyenne glissante et double seuil). Il ne distingue pas un bouton d'un grain de beauté.

### 4.6 Teinte et copie de look
Médiane Lab des deux joues ; catégorie par l'angle ITA = arctan((L - 50) / b) [10] ; 12 teintes
génériques classées par distance CIEDE2000 [11]. La copie de look extrait la couleur des lèvres,
des paupières et des joues d'une photo ; la photo n'est pas enregistrée.

### 4.7 Logique applicative
| Indicateur ou événement | Règle |
|---|---|
| Alertes | tête tournée ou inclinée, trop loin, trop près, image sombre, visage couvert ou perdu |
| Clignement, sourire, clin d'œil | scores d'expression maintenus, avec délai de réarmement |
| Trajectoire | position du nez image par image, dans le rapport CSV |
| Réduction du tremblement | accélération des points affichés contre celle des points bruts |
| Rapport de session | détection, occlusion, comptages, événements datés (JSON, CSV) |

## 5. Données et vie privée
Aucun entraînement : les données servent au réglage et à l'évaluation.

- **Vidéos du binôme** : **[À COMPLÉTER : nombre, durée, résolution, appareil, lumière, personnes]**,
  selon `protocole_donnees.md`, avec `consentement.md` signé. Séparation dev / test.
- **Annotations** : 6 points par image (coins des yeux et de la bouche).
- **Visages de réglage et de mesure** : images de personnes fictives générées par StyleGAN
  (illustration publiée par NVIDIA, licence CC BY-NC 4.0), non redistribuées dans le dépôt. Deux
  visages servent au réglage, quatre autres à la mesure.

Les vidéos et annotations ne sont pas publiées. Le serveur n'écoute qu'en local.

## 6. Résultats
Mesures sur quatre visages de synthèse qui n'ont pas servi au réglage, processeur i7-11800H.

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

### 6.2 Occlusion
Un objet de contour connu est collé sur la bouche et une joue ; on compte la part de ses pixels
modifiés par le look « Evening ».

| Objet | Sans gestion | Avec gestion |
|---|---|---|
| carte unie | 25,0 % | 0,1 % |
| main | 15,0 % | 4,7 % |

La main reste le cas difficile : sa couleur est celle de la peau, et près du bord coupé du collage
elle est prise pour le visage. Le seuil de confiance de la segmentation (0,5 à 0,9) a été choisi sur
les visages de réglage : un seuil plus strict supprimait aussi du maquillage légitime.

### 6.3 Robustesse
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

### 6.4 Copie de look
Chacune des 26 teintes est appliquée à 4 visages, puis retrouvée depuis l'image maquillée : teinte
exacte dans **31 %** des cas, parmi les trois plus proches dans **50 %** (hasard : 4 % et 12 %). La
couleur extraite reste influencée par la lèvre naturelle et par des teintes voisines : la fonction
donne une couleur proche, pas une référence de produit.

### 6.5 Vitesse (aperçu en 960 px, visage d'environ 330 px)
| Étape | Médiane |
|---|---|
| suivi des points | 31 ms |
| maquillage, look Natural | 61 ms |
| maquillage, look Evening (les 11 effets) | 84 ms |
| segmentation (fil séparé, hors boucle) | 280 ms |

Dans l'application : **7 à 10 images par seconde** selon la charge de la machine. Ces mesures ont été
prises pendant que d'autres programmes occupaient une partie du processeur ; **[À COMPLÉTER : refaire
sur une machine au repos]**.
L'export de fichier garde la pleine résolution. C'est la principale limite pour le direct.

### 6.6 Précision et stabilité sur nos vidéos
**[À COMPLÉTER]** : `python scripts/run_evaluation.py --videos "data/raw/test/*.mp4"`, puis recopier
les tableaux « Stabilisation on filmed videos » et « Landmark accuracy » de `results/RESULTS.md`.

### 6.7 Analyse des erreurs
**[À COMPLÉTER : une capture par échec, scénario, cause probable, correction envisagée]**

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

## 8. Limites et perspectives
- Une main rapide est maquillée pendant le court délai de segmentation.
- Mèches fines, montures épaisses et profils extrêmes restent difficiles.
- Rendu 2D : ni le relief ni la brillance réelle d'un produit ne sont simulés.
- Les couleurs dépendent de la caméra et de l'éclairage ; les teintes sont génériques.
- L'association par centre peut échouer si deux personnes se croisent.
- MediaPipe en Python sous Windows n'utilise pas le GPU.
- 7 à 10 images par seconde en direct avec tous les effets : suivi et rendu se font l'un après
  l'autre sur le CPU ; les exécuter en parallèle est la première amélioration à faire.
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

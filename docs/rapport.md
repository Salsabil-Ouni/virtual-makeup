# Virtual Makeup Assistant : documentation technique

> Les passages marqués **[À COMPLÉTER]** dépendent de vos vidéos et de vos mesures.

## 1. Problématique et objectifs
Essayer un maquillage sans l'appliquer suppose que chaque effet reste collé à la bonne zone
pendant que le visage bouge, parle et tourne. Objectifs : (1) localiser précisément les zones à
maquiller, (2) limiter le tremblement sans retard visible, (3) fonctionner sur CPU,
(4) aller au-delà de l'affichage de points : rendu réaliste et recommandation de teinte.

## 2. Étude comparative
| Solution | Points | Atouts | Limites pour ce projet |
|---|---|---|---|
| MediaPipe Face Landmarker | 478 | contours denses (lèvres, paupières, sourcils), CPU, mode vidéo, gratuit | sensible aux occlusions |
| dlib (ensemble d'arbres) | 68 | léger, très utilisé | peu de points, pas de points sur les joues ni le front |
| OpenCV Haar + LBF | 68 | léger, sans dépendance | détecteur surtout frontal, pas de suivi temporel |
| FAN (face-alignment) | 68 | robuste aux poses | lent sans GPU, peu de points |

**Choix : MediaPipe**, pour la densité des points et l'exécution sur CPU. **Haar + LBF** sert de
référence dans la comparaison chiffrée (section 6). Aucun fine-tuning : le modèle préentraîné
fournit déjà les points nécessaires. **[À COMPLÉTER : à confirmer par vos mesures]**

## 3. Architecture
Image → détection et suivi (`tracker.py`) → association des visages par centre le plus proche →
filtre temporel (`smoothing.py`) → effets (`render.py`, `effects.py`) → interface (`app.py`).

## 4. Méthodes
- **Stabilisation** : filtre One Euro (Casiez et al., 2012). La fréquence de coupure augmente avec
  la vitesse : lissage fort à l'arrêt, faible en mouvement. La vitesse est normalisée par la taille
  du visage. Références : sans filtre et moyenne exponentielle.
- **Perte de suivi** : une piste est supprimée après 5 images sans détection.
- **Rendu** : masques polygonaux adoucis ; mélange dans l'espace Lab qui conserve une partie de la
  luminance ; l'intérieur de la bouche et les yeux sont exclus ; fond de teint par filtre bilatéral.
- **Imperfections** : écart à une image filtrée par médiane (plus rouge ou plus sombre), petites composantes
  connexes seulement, puis inpainting. Ne distingue pas un bouton d'un grain de beauté.
- **Pose** : le rapport des distances nez-bords du visage atténue les effets du côté caché.
- **Carnation** : ITA = arctan((L - 50) / b) sur les deux joues, classes de Del Bino et al. (2006),
  chaque classe étant associée à un look. L'association classe-look est un choix de conception,
  non validé auprès d'utilisateurs. L'estimation dépend de l'éclairage.

## 5. Données
Vidéos filmées par le binôme. **[À COMPLÉTER : nombre, durée, résolution, appareil, lumière,
personnes filmées et leur consentement]**. Scénarios : visage fixe, rotation gauche/droite,
inclinaison, distance, parole et sourire, faible lumière, lunettes, main devant le visage, deux visages.

Séparation : `data/raw/dev` pour le réglage, `data/raw/test` pour l'évaluation uniquement.
Il n'y a pas d'entraînement. Les vidéos ne sont pas publiées sur GitHub.

Annotations : 6 points par image (coins des yeux et de la bouche), 10 images par vidéo de test.

## 6. Résultats
### 6.1 Précision (`results/accuracy.csv`)
NME = erreur moyenne / distance entre les coins externes des yeux.

| Modèle | Images | Visages manqués | NME (%) | NME P90 (%) | ms/image |
|---|---|---|---|---|---|
| MediaPipe | [À COMPLÉTER] | | | | |
| Haar + LBF | [À COMPLÉTER] | | | | |

### 6.2 Stabilité (`results/stability.csv`)
Sans vérité terrain : `jitter_still` mesure le tremblement visage immobile, `lag_moving` l'écart aux
points bruts en mouvement rapide.

| Filtre | Tremblement à l'arrêt | Retard en mouvement |
|---|---|---|
| aucun | [À COMPLÉTER] | 0 (référence) |
| EMA | [À COMPLÉTER] | |
| One Euro | [À COMPLÉTER] | |

### 6.3 Taux de détection et vitesse par scénario
**[À COMPLÉTER]**

### 6.4 Analyse des erreurs
**[À COMPLÉTER : images en échec, causes observées]**

## 7. Limites
- Pas de gestion des occlusions : une main devant le visage peut être maquillée.
- Les cheveux sur le front peuvent recevoir du fond de teint.
- Rendu 2D : l'éclairage et la brillance du produit ne sont pas simulés.
- Les couleurs perçues dépendent de la caméra et de l'éclairage.
- L'association des visages par centre peut échouer si deux personnes se croisent.

## 8. Références
- Casiez, Roussel, Vogel. *1€ Filter*. CHI 2012.
- Kartynnik et al. *Real-time Facial Surface Geometry from Monocular Video on Mobile GPUs*. 2019.
- Del Bino, Sok, Bessac, Bernerd. *Relationship between skin response to ultraviolet exposure and skin color type*. 2006.
- Ren et al. *Face Alignment at 3000 FPS via Regressing Local Binary Features*. CVPR 2014.

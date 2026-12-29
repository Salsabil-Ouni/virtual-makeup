"""Build the defence slides (docs/soutenance.pptx) from the current results.

    python scripts/make_slides.py

Run it again after each evaluation: tables and charts are read from results/.
Screenshots placed in docs/images/*.png are added on demonstration slides.
"""
import csv
from pathlib import Path

import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
INK, PINK, SOFT, WHITE = (RGBColor(0x4A, 0x20, 0x38), RGBColor(0xC9, 0x3D, 0x7A),
                          RGBColor(0xFF, 0xF3, 0xF8), RGBColor(0xFF, 0xFF, 0xFF))
FILTER_NAMES = {"none": "sans filtre", "ema": "moyenne mobile", "one_euro": "One Euro",
                "rigid_shape": "tête et forme (retenu)", "flow": "flot optique",
                "built_in": "lissage interne du modèle"}
CONDITION_NAMES = {"clean": "image d'origine", "low light": "faible lumière", "very low light": "très faible lumière",
                   "overexposed": "surexposée", "blur": "floue", "sensor noise": "bruit du capteur",
                   "low resolution": "basse résolution", "rotated 20 deg": "tournée de 20°",
                   "lower face covered": "bas du visage caché"}


def read(name):
    path = RESULTS / name
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


class Deck:
    def __init__(self):
        self.presentation = Presentation()
        self.presentation.slide_width, self.presentation.slide_height = Inches(13.333), Inches(7.5)

    def slide(self, title):
        slide = self.presentation.slides.add_slide(self.presentation.slide_layouts[6])
        fill = slide.background.fill
        fill.solid()
        fill.fore_color.rgb = SOFT
        bar = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.5), Inches(0.35), Inches(0.14), Inches(0.75))
        bar.fill.solid()
        bar.fill.fore_color.rgb = PINK
        bar.line.fill.background()
        self.text(slide, title, 0.8, 0.3, 12, 0.9, size=30, colour=PINK, bold=True)
        return slide

    @staticmethod
    def text(slide, content, x, y, w, h, size=18, colour=INK, bold=False):
        frame = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
        frame.word_wrap = True
        for i, line in enumerate(content if isinstance(content, list) else [content]):
            paragraph = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            paragraph.text = line
            paragraph.space_after = Pt(10)
            paragraph.font.size, paragraph.font.bold = Pt(size), bold
            paragraph.font.color.rgb = colour

    def bullets(self, title, lines, size=20):
        slide = self.slide(title)
        self.text(slide, [f"♡  {line}" for line in lines], 0.8, 1.5, 11.8, 5.5, size=size)
        return slide

    def table(self, slide, rows, x, y, w, size=14):
        shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(0.4 * len(rows)))
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                cell = shape.table.cell(r, c)
                cell.text = str(value)
                cell.fill.solid()
                cell.fill.fore_color.rgb = PINK if r == 0 else WHITE
                font = cell.text_frame.paragraphs[0].font
                font.size, font.bold = Pt(size), r == 0
                font.color.rgb = WHITE if r == 0 else INK

    def picture(self, slide, path, x, y, w):
        if path.exists():
            slide.shapes.add_picture(str(path), Inches(x), Inches(y), width=Inches(w))


def main():
    deck = Deck()
    cover = deck.slide("Virtual Makeup Assistant")
    deck.text(cover, ["Projet semestriel 4 : Landmark Tracking", "5e année Génie Informatique (DS)",
                      "Binôme : Salsabil Ouni  et  ____________________"], 0.8, 2.2, 11.5, 3, size=26)

    deck.bullets("Problématique", [
        "Essayer un maquillage sans l'appliquer",
        "Les effets doivent rester en place quand le visage bouge, parle et tourne",
        "Sans trembler, sans retard, sans peindre les mains ni les cheveux",
        "Sur un ordinateur portable, sans envoyer d'images sur Internet"])

    deck.bullets("Objectifs et scénarios de test", [
        "Effets précis et stables : immobile, rotation, inclinaison, distance",
        "Dents, yeux, mains et cheveux non maquillés : parole, sourire, main devant le visage",
        "Conditions difficiles : faible lumière, lunettes, deux personnes",
        "Faisabilité : Python sur un portable, sans GPU, sans Internet, sans entraînement"])

    slide = deck.slide("Étude comparative")
    deck.table(slide, [["Solution", "Points", "Atout", "Limite"],
                       ["MediaPipe Face Landmarker (retenu)", "478", "dense, CPU, mode vidéo", "prédit aussi les zones cachées"],
                       ["dlib (arbres de régression)", "68", "léger, classique", "rien sur joues et front"],
                       ["OpenCV Haar + LBF (référence)", "68", "très léger", "surtout de face"],
                       ["FAN (face-alignment)", "68", "robuste aux poses", "lent sans GPU"]], 0.8, 1.6, 11.8, 16)

    deck.bullets("Architecture", [
        "Image (webcam ou vidéo)",
        "Face Landmarker : 478 points, pose de la tête, expressions",
        "Association des visages puis filtre temporel",
        "Segmentation de la peau (fil séparé), masque déplacé avec le suivi",
        "11 effets de maquillage, puis interface web locale",
        "Logique métier : alertes, gestes, indicateurs, teinte, copie de look"])

    slide = deck.bullets("Application", [
        "Looks, teintes, finitions, styles de cils et d'eye-liner", "Curseur avant / après",
        "Copier le look d'une photo, trouver sa teinte", "Mode mains libres : sourire pour une photo",
        "Enregistrement, export, rapport de session"], size=18)
    images = sorted((ROOT / "docs" / "images").glob("*.png"))
    if images:
        deck.picture(slide, images[0], 7.3, 1.6, 5.5)

    rows = read("models.csv")
    if rows:
        slide = deck.slide("Comparaison chiffrée des modèles")
        deck.table(slide, [["Modèle", "Visage trouvé", "Très faible lumière", "Écart %", "Tremblement %", "ms / image"]] +
                   [[r["model"], f"{float(r['detection_rate']):.1%}", f"{float(r['found very low light']):.0%}",
                     f"{float(r['deviation_percent']):.2f}", f"{float(r['jitter_percent']):.2f}",
                     f"{float(r['median_ms']):.0f}"] for r in rows], 0.8, 1.8, 11.8, 16)
        deck.text(slide, f"{rows[0]['images']} images identiques pour les deux modèles, 6 points communs. "
                  "Mesure la robustesse et la constance, pas la précision.", 0.8, 3.6, 11.8, 0.6, size=14)

    deck.bullets("Données et vie privée", [
        "Aucun entraînement : les données servent au réglage et à l'évaluation",
        "Visages fictifs StyleGAN (CC BY-NC 4.0) : 2 pour le réglage, 4 pour la mesure",
        "Nos vidéos : webcam, accord des personnes filmées, jamais publiées",
        "Précision (NME) sur nos vidéos : annotation manuelle pas encore réalisée"])

    rows = read("synthetic_benchmark.csv")
    if rows:
        names = list(dict.fromkeys(r["filter"] for r in rows))
        mean = lambda n, k: np.mean([float(r[k]) for r in rows if r["filter"] == n])
        still = {r["filter"]: float(r["jitter"]) for r in rows if r["motion"] == "still"}
        slide = deck.slide("Stabilisation : vérité terrain exacte")
        deck.table(slide, [["Filtre", "Erreur moyenne %", "Tremblement moyen %", "Tremblement à l'arrêt %"]] +
                   [[FILTER_NAMES.get(n, n), f"{mean(n, 'error'):.3f}", f"{mean(n, 'jitter'):.3f}", f"{still[n]:.3f}"]
                    for n in names], 0.8, 1.3, 11.8, 13)
        deck.picture(slide, RESULTS / "figures" / "benchmark_jitter.png", 3.9, 4.25, 5.4)
        deck.text(slide, "Visages générés, mouvements connus. % de la distance entre les yeux.", 0.8, 7.0, 11.8, 0.4, size=12)

    rows = read("stability.csv")
    if rows:
        names = list(dict.fromkeys(r["filter"] for r in rows))
        mean = lambda n, k: np.mean([float(r[k]) for r in rows if r["filter"] == n])
        slide = deck.slide("Stabilisation sur nos vidéos")
        deck.table(slide, [["Filtre", "Tremblement à l'arrêt %", "Tremblement moyen %", "Retard %"]] +
                   [[FILTER_NAMES.get(n, n), f"{mean(n, 'jitter_still'):.2f}", f"{mean(n, 'jitter_all'):.2f}",
                     f"{mean(n, 'lag_moving'):.2f}"] for n in names], 0.8, 1.6, 11.8, 16)
        deck.text(slide, f"{len({r['video'] for r in rows})} clips webcam, visage immobile. % de la distance "
                  "entre les yeux. Précision (NME) non mesurée.", 0.8, 5.4, 11.8, 0.6, size=14)

    rows = read("occlusion.csv")
    if rows:
        slide = deck.slide("Occlusion : la main presque épargnée")
        deck.table(slide, [["Objet", "Gestion d'occlusion", "Pixels de l'objet maquillés"]] +
                   [[{"card": "carte unie", "hand": "main"}.get(r["object"], r["object"]),
                     "activée" if r["occlusion_handling"] == "on" else "désactivée",
                     f"{float(r['object_pixels_painted_percent']):.1f} %"] for r in rows], 2.5, 1.8, 8)
        deck.text(slide, f"Objet de contour connu collé sur la bouche et une joue, {rows[0]['frames']} images.",
                  2.5, 4.2, 8, 0.5, size=14)

    rows = read("robustness.csv")
    if rows:
        slide = deck.slide("Robustesse")
        deck.table(slide, [["Condition", "Visage trouvé", "Écart des points %"]] +
                   [[CONDITION_NAMES.get(r["condition"], r["condition"]), f"{float(r['detection_rate']):.0%}", f"{float(r['deviation_percent']):.2f}"]
                    for r in rows], 2, 1.4, 9.3)

    rows = read("speed.csv")
    if rows:
        wanted = {"tracking": "suivi des points", "look: Natural": "maquillage, look Natural",
                  "look: Evening": "maquillage, look Evening", "segmentation (background thread)": "segmentation (fil séparé)"}
        slide = deck.slide("Vitesse sur CPU")
        deck.table(slide, [["Étape", "Médiane (ms)", "P90 (ms)"]] +
                   [[wanted[r["stage"]], f"{float(r['median_ms']):.0f}", f"{float(r['p90_ms']):.0f}"]
                    for r in rows if r["stage"] in wanted], 2.5, 1.8, 8, 16)

    rows = read("transfer.csv")
    if rows:
        deck.bullets("Copie de look", [
            f"{rows[0]['shades']} teintes retrouvées depuis une image maquillée, {rows[0]['trials']} essais",
            f"Teinte exacte : {float(rows[0]['top1_accuracy']):.0%} ; parmi les trois plus proches : "
            f"{float(rows[0]['top3_accuracy']):.0%}",
            "Donne une couleur proche, pas une référence de produit"])

    accuracy = read("accuracy.csv")
    if accuracy:
        slide = deck.slide("Précision sur nos vidéos annotées")
        deck.table(slide, [["Modèle", "Images", "Visages manqués", "NME %", "ms / image"]] +
                   [[r["model"], r["frames"], r["missed"], f"{float(r['nme_percent']):.2f}",
                     f"{float(r['median_ms']):.0f}"] for r in accuracy], 0.8, 1.6, 11.8, 16)

    deck.bullets("Difficultés et solutions", [
        "Le détecteur « voit » le visage à travers la main : ajout d'une segmentation",
        "Segmentation trop lente (≈ 100 à 300 ms) : fil séparé et masque déplacé avec le suivi",
        "Front non couvert : contour relevé vers la racine des cheveux",
        "Le lissage interne du modèle retarde les points : remplacé par le nôtre, réglé sur vérité terrain",
        "Cils et enlumineur artificiels : variation aléatoire fixe et dégradés doux"])

    deck.bullets("Limites et perspectives", [
        "Une main très rapide n'est prise en compte qu'après un court délai",
        "Rendu 2D : ni relief ni brillance réelle du produit",
        "Couleurs dépendantes de la caméra et de l'éclairage",
        "Perspectives : GPU, segmentation plus rapide, gamme de teintes réelle, évaluation utilisateurs"])

    deck.bullets("Démonstration", ["Webcam en direct", "Vidéo inédite, sans modifier le code", "Vos questions"], 26)

    target = ROOT / "docs" / "soutenance.pptx"
    deck.presentation.save(target)
    print("written", target)


if __name__ == "__main__":
    main()

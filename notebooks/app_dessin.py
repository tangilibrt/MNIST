#
import tkinter as tk
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageTk
import json
import os

CHEMIN_CAS = "cas_test.json"

from pretraitement import preparer, MEAN, STD
from mnist_utils import CNN_GAP

TAILLE = 280  # côté de la zone de dessin, en pixels
RAYON = 10  # rayon du pinceau
CHEMIN_MODELE = "../models/cnngap-c32-c64-c256_bn_do025_aug_adamw-lr1e-3-wd1e-2_cos30_mnist_val9920.pt"


def charger_modele(chemin):
    model = CNN_GAP(p_dropout=0.25, use_bn=True, n3=256)
    model.load_state_dict(torch.load(chemin, map_location="cpu"))
    model.eval()
    return model


class AppDessin:
    def __init__(self, fenetre, model):
        self.fenetre = fenetre
        self.model = model

        # Colonne 0 : Zone de dessin
        self.canvas = tk.Canvas(fenetre, width=TAILLE, height=TAILLE, bg="black", cursor="cross")
        self.canvas.grid(row=0, column=0, rowspan=3, padx=10, pady=10)
        tk.Button(fenetre, text="Effacer", command=self.effacer).grid(row=3, column=0, pady=(0, 10))

        # Ligne du bas, colonnes 1 et 2 : nom du cas + bouton de sauvegarde
        self.entree_nom = tk.Entry(fenetre, width=18)
        self.entree_nom.insert(0, "normal")
        self.entree_nom.grid(row=3, column=1, pady=(0, 10))
        tk.Button(fenetre, text="Sauver cas", command=self.sauver_cas).grid(row=3, column=2, pady=(0, 10))

        self.image = Image.new("L", (TAILLE, TAILLE), 0)
        self.draw = ImageDraw.Draw(self.image)

        # Colonne 1 : prédiction, confiance, aperçu
        self.label_chiffre = tk.Label(fenetre, text="?", font=("Verdana", 60))
        self.label_chiffre.grid(row=0, column=1, padx=10)
        self.label_confiance = tk.Label(fenetre, text="", font=("Verdana", 14))
        self.label_confiance.grid(row=1, column=1)
        self.label_apercu = tk.Label(fenetre)
        self.label_apercu.grid(row=2, column=1, padx=10)

        # Colonne 2 : les 10 barres de proba
        self.canvas_barres = tk.Canvas(fenetre, width=230, height=TAILLE, bg="white", highlightthickness=0)
        self.canvas_barres.grid(row=0, column=2, rowspan=3, padx=10)

        # État
        self.precedent = None  # dernière position de la souris pendant un trait
        self.a_change = False  # drapeau : le dessin a changé depuis la dernière prédiction

        # Événements souris
        self.canvas.bind("<ButtonPress-1>", self.dessiner)
        self.canvas.bind("<B1-Motion>", self.dessiner)
        self.canvas.bind("<ButtonRelease-1>", self.relacher)

        self.boucle_prediction()  # lance la boucle toutes les 150 ms

    def dessiner(self, event):
        x, y, r = event.x, event.y, RAYON
        if self.precedent is not None:
            x0, y0 = self.precedent
            self.canvas.create_line(x0, y0, x, y, fill="white", width=2 * r, capstyle=tk.ROUND)
            self.draw.line([x0, y0, x, y], fill=255, width=2 * r)
        # un disque au point courant : bout arrondi du trait côté image Pillow
        self.canvas.create_oval(x - r, y - r, x + r, y + r, fill="white", outline="white")
        self.draw.ellipse([x - r, y - r, x + r, y + r], fill=255)

        self.precedent = (x, y)
        self.a_change = True

    def relacher(self, event):
        self.precedent = None  # le prochain clic commence un nouveau trait

    def effacer(self):
        self.canvas.delete("all")
        self.draw.rectangle([0, 0, TAILLE, TAILLE], fill=0)
        self.a_change = True  # pour remettre l'affichage à zéro

    def sauver_cas(self):
        brut = np.array(self.image)                  # (280, 280) uint8
        prep = preparer(brut)
        if prep is None:
            print("Dessin vide : rien à sauver")
            return

        x = torch.from_numpy(prep)[None, None]
        with torch.no_grad():
            probas = torch.softmax(self.model(x), dim=1)[0]

        # Relire les cas existants, ajouter le nouveau, tout réécrire
        cas = []
        if os.path.exists(CHEMIN_CAS):
            with open(CHEMIN_CAS, "r", encoding="utf-8") as f:
                cas = json.load(f)

        cas.append({
            "nom": self.entree_nom.get(),
            "brut": brut.tolist(),                   # 280 × 280 entiers
            "prepare": prep.tolist(),                # 28 × 28 flottants normalisés
            "probas": probas.tolist(),               # 10 flottants
        })

        with open(CHEMIN_CAS, "w", encoding="utf-8") as f:
            json.dump(cas, f)

        print(f"Cas « {self.entree_nom.get()} » sauvé ({len(cas)} au total)")

    def boucle_prediction(self):
        if self.a_change:
            self.a_change = False
            self.predire()
        self.fenetre.after(150, self.boucle_prediction)  # se reprogramme

    def predire(self):
        self.canvas_barres.delete("all")
        img_prepd = preparer(np.array(self.image))
        if img_prepd is None:  # dessin vide
            self.label_chiffre.config(text="?")
            self.label_confiance.config(text="")
            return

        x_prep = torch.from_numpy(img_prepd).unsqueeze(0).unsqueeze(0)  # (1, 1, 28, 28)
        with torch.no_grad():
            probas = torch.softmax(self.model(x_prep), dim=1)[0]  # (10,), un seul appel
        chiffre = probas.argmax().item()

        self.label_chiffre.config(text=str(chiffre))
        self.label_confiance.config(text=f"{probas[chiffre].item():.1%}")

        largeur = 23
        bas = TAILLE - 20  # 20 px réservés en bas pour les chiffres
        for k in range(10):
            hauteur = probas[k].item() * (bas - 10)  # 10 px de marge en haut
            couleur = "black" if k == chiffre else "#999999"
            self.canvas_barres.create_rectangle(k * largeur + 3, bas - hauteur, (k + 1) * largeur - 3, bas,
                                                fill=couleur, outline="")
            self.canvas_barres.create_text(k * largeur + largeur / 2, bas + 10, text=str(k), font=("Verdana", 11))

if __name__ == "__main__":
    model = charger_modele(CHEMIN_MODELE)
    fenetre = tk.Tk()
    app = AppDessin(fenetre, model)
    fenetre.mainloop()

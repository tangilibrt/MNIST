# Ce script python a pour but de prétraiter les images avant de les faire passer par le modele de
# classification de chiffre entrainé sur MNIST.
# L'objectif c'est de transformer les images dessinées à la main en quelque chose dans le format des images
# du MNIST que le modele connait bien.
#
# Le dessin à main levée des chiffres va d'abord avoir lieu sur tkinter grâce au fichier app_dessin.py pour le
# prototypage et le reglage du prétraitement, mais le développement de ce prétraitement doit prendre en compte le fait
# que le code sera ensuite converti en JS pour être déployé sur une page web statique afin de proposer une démo
# accessible en ligne. Ainsi les bibliotheques "boîtes noire" pour lisser ou redimensionner sont à proscrire afin de
# faire de ce code quelque chose de reproductible en JS facilement.
from tarfile import data_filter

import numpy as np
from sympy.physics.quantum.circuitplot import pyplot
import matplotlib.pyplot as plt

test_image = np.zeros((280, 280), dtype=np.uint8)
test_image[60:80, 80:200] = 255                                              # barre du haut
for r in range(80, 230): test_image[r, 200 - (r - 80) // 2 - 10 : 200 - (r - 80) // 2 + 10] = 255   # jambe en diagonale

MEAN, STD = 0.1307, 0.3081


def boite_englobante(img):
    """
    img : tableau (H, W), 0 = fond, > 0 = trait
    -> (r0, r1, c0, c1) : plus petit rectangle contenant le trait, fins EXCLUES
       (img[r0:r1, c0:c1] donne exactement le dessin), ou None si l'image est vide
    """
    lignes, colonnes = np.nonzero(img)
    if lignes.size == 0:
        return None
    return int(lignes.min()), int(lignes.max()) + 1, int(colonnes.min()), int(colonnes.max()) + 1


def carre(img, boite):
    r0,r1,c0,c1 = boite
    if r1-r0 < c1-c0:
        taille_cote_long = c1-c0
        new_carre = np.zeros((taille_cote_long,taille_cote_long))
        new_carre[(taille_cote_long-(r1-r0))//2:taille_cote_long-((taille_cote_long-(r1-r0))//2), 0:taille_cote_long] = img[r0:r1, c0:c1]
        return new_carre
    elif r1-r0 > c1-c0:
        taille_cote_long = r1 - r0
        new_carre = np.zeros((taille_cote_long, taille_cote_long))
        new_carre[ 0:taille_cote_long, (taille_cote_long-(c1-c0))//2:taille_cote_long-((taille_cote_long-(c1-c0))//2)] = img[r0:r1, c0:c1]
        return new_carre
    else:
        return img[r0:r1,c0:c1]


def reduire(carre, taille=20):
    reduced_carre = np.zeros((20,20),dtype=np.float32)
    for i in range(taille):
        for j in range(taille):
            r_debut = (i * len(carre))// taille
            r_fin = max(r_debut+1,((i+1)*len(carre))//taille) # pour eviter le cas du bloc vide
            c_debut = (j * len(carre))// taille
            c_fin = max(c_debut+1, ((j+1)*len(carre))// taille)
            reduced_carre[i,j] = carre[r_debut:r_fin,c_debut:c_fin].mean()
    return reduced_carre


def placer(petit, taille=28):
    sortie = np.zeros((taille,taille),dtype=np.float32)
    n = petit.shape[0]
    gap = (taille-n)//2
    sortie[gap:gap+n,gap:gap+n] = petit
    return sortie


def centrer_masse(img):
    lignes = np.arange(img.shape[0]).reshape(28,1)
    colonnes = np.arange(img.shape[0]).reshape(1,28)
    rc = np.sum(img*lignes)/np.sum(img)
    cc = np.sum(img*colonnes)/np.sum(img)
    decalage_vertical = int((img.shape[0]/2 - rc).round())
    decalage_horizontal = int((img.shape[0]/2 - cc).round())
    sortie = np.roll(img,decalage_vertical,0)
    sortie = np.roll(sortie,decalage_horizontal,1)
    return sortie

def preparer(img):
    boite = boite_englobante(img)
    img = carre(img, boite)
    img = reduire(img, taille=20)
    img = placer(img, taille=28)
    img = centrer_masse(img)

    img = img / 255.0  # 0..255 → 0..1
    img = (img - MEAN) / STD  # même normalisation qu'à l'entraînement
    return img.astype(np.float32)
    return img



"""Donnees SYNTHETIQUES de secours : meme schema que les vraies donnees."""
import numpy as np
import pandas as pd
def generer(annees, n_produits=60, graine=7):
    rng = np.random.default_rng(graine)
    # alea climatique commun : meme tirage pour v1 et v2 (v1 est incluse dans v2)
    choc = dict(zip(range(2010, 2023), rng.normal(0, 0.25, 13)))
    for a in (2016, 2018, 2022):                  # annees seches
        choc[a] -= 0.45
    taille = rng.lognormal(11.5, 1.0, n_produits)  # superficie de depart (ha)
    rend = rng.lognormal(1.0, 0.8, n_produits)     # rendement moyen du produit
    sens = rng.uniform(0.3, 1.0, n_produits)       # sensibilite cachee a la secheresse
    lignes = []
    for z in range(n_produits):
        sup = taille[z]
        for a in range(2010, 2023):
            sup *= rng.normal(1.0, 0.04)           # la superficie evolue lentement
            aleas = rng.lognormal(0, 0.05)
            prod = sup * rend[z] * max(0.05, 1 + sens[z] * choc[a]) * aleas
            if a in annees:
                lignes.append((a, f'produit-{z:02d}', round(sup), round(prod)))
    return pd.DataFrame(lignes, columns=['annee', 'produit', 'superficie', 'production'])
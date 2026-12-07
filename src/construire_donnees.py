"""Construit data/production.csv : v1 = 2010 a 2018, v2 = 2010 a 2022."""
import os
import sys
import pandas as pd
from harmoniser import harmoniser
FICHIER = 'donnees/brut/production_vegetale_2010_2022.xlsx'
DERNIERE = {'v1': 2018, 'v2': 2022}        # derniere annee incluse dans chaque version
NOMBRES = ['superficie', 'production', 'superficie_prec', 'production_prec']
def avec_annee_precedente(df):
    """Ajoute la superficie et la production de l'annee d'avant (connues au moment de decider)."""
    df = df.sort_values(['produit', 'annee']).copy()
    g = df.groupby('produit')
    df['superficie_prec'] = g['superficie'].shift(1)
    df['production_prec'] = g['production'].shift(1)
    df['annee_prec'] = g['annee'].shift(1)
    df = df[(df['annee_prec'] == df['annee'] - 1) & (df['production_prec'] > 0)]
    return df.drop(columns='annee_prec')
args = [a for a in sys.argv[1:] if not a.startswith('--')]
version = args[0] if args else 'v1'
derniere = DERNIERE[version]
if '--secours' in sys.argv:                # donnees synthetiques
    from donnees_secours import generer
    brut = generer(range(2010, derniere + 1))
else:                                      # vraies donnees data.gov.ma
    brut = harmoniser(FICHIER)
    brut = brut[brut['annee'] <= derniere]
df = avec_annee_precedente(brut)
df[NOMBRES] = df[NOMBRES].astype(float)
df = df[['annee', 'produit'] + NOMBRES].reset_index(drop=True)
os.makedirs('data', exist_ok=True)
df.to_csv('data/production.csv', index=False)
print(f'data/production.csv ({version}) :', len(df), 'lignes,',
      df['produit'].nunique(), 'produits, annees', int(df['annee'].min()), '->',
      int(df['annee'].max()))
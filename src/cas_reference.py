"""Aide au choix du cas de reference : un produit, une annee, quatre valeurs a noter UNE fois."""
import pandas as pd
COLS = ['annee', 'superficie', 'superficie_prec', 'production_prec']
df = pd.read_csv('data/production.csv')
print(df[COLS].describe().round(0).to_string())
der = df[df['annee'] == df['annee'].max()]
med = der.iloc[(der['superficie'] - der['superficie'].median()).abs().argsort()[:1]]
print('\nproposition (ligne proche de la mediane, derniere annee) :')
print(med[['produit'] + COLS].round(0).to_string(index=False))
print("\nNotez ces 4 valeurs, puis remplacez-les partout ou figure le commentaire REFERENCE.")
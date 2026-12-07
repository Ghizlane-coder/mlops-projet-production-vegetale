"""Analyse exploratoire rapide de data/production.csv."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
df = pd.read_csv('data/production.csv')
df['variation_pct'] = (df['production'] / df['production_prec'] - 1) * 100
annees = sorted(int(a) for a in df['annee'].unique())
print(df.shape, '| annees :', annees, '| produits :', df['produit'].nunique())
print(df.describe().round(2).to_string())
print('\nvaleurs manquantes :', int(df.isna().sum().sum()))
print('\nvariation mediane par annee (%) :')
print(df.groupby('annee')['variation_pct'].median().round(1).to_string())
print('\ncorrelations avec la variation de production :')
print(df.drop(columns='produit').corr()['variation_pct'].round(3).to_string())
df['variation_pct'].clip(-100, 200).hist(bins=40)
plt.xlabel('variation de production vs annee precedente (%, tronquee a [-100 ; 200])')
plt.ylabel('nombre de lignes (produit x annee)')
plt.savefig('reports/eda_variation.png', dpi=110, bbox_inches='tight')
print('graphique ecrit : reports/eda_variation.png')
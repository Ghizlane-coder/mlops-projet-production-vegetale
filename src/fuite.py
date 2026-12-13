import pandas as pd
from flaml import AutoML
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
df = pd.read_csv('data/production.csv')
variation = (df['production'] / df['production_prec'] - 1) * 100
df['baisse_forte'] = (variation <= variation.quantile(0.30)).astype(int)
# Colonne piegee : la production de l'annee sert a DEFINIR la cible. Elle n'est
# connue qu'apres la recolte : au moment de decider, on ne l'a pas.
X = df[['annee', 'superficie', 'superficie_prec', 'production_prec', 'production']]
y = df['baisse_forte']
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42)
a = AutoML()
a.fit(Xtr, ytr, task='classification', metric='f1', time_budget=30, seed=42, verbose=0)
print('famille retenue :', a.best_estimator)
modele = a.model.estimator
if hasattr(modele, 'feature_importances_'):        # quelle variable pese le plus ?
    imp = sorted(zip(X.columns, modele.feature_importances_), key=lambda t: -t[1])
    print('importance des variables :', [(c, round(float(v), 3)) for c, v in imp])
print('F1 en test, avec la colonne piegee :', round(f1_score(yte, a.predict(Xte)), 4))
Xprod = Xte.copy()
Xprod['production'] = 0                            # avant la recolte, le bilan n'existe pas
print('F1 "en production" (colonne vide) :',
      round(f1_score(yte, a.predict(Xprod), zero_division=0), 4))
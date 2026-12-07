import json
import os
import yaml
import pandas as pd
from sklearn.model_selection import train_test_split
p = yaml.safe_load(open('params.yaml', encoding='utf-8'))['preparation']
df = pd.read_csv('data/production.csv')
# variation de la production par rapport a l'annee precedente (en %)
df['variation_pct'] = (df['production'] / df['production_prec'] - 1) * 100
train, test = train_test_split(df, test_size=p['test_size'],
                               random_state=p['random_state'])
train, test = train.copy(), test.copy()
seuil = float(train['variation_pct'].quantile(p['part_baisse']))   # calcule sur le train seul
for d in (train, test):
    d['baisse_forte'] = (d['variation_pct'] <= seuil).astype(int)
cols = ['annee', 'superficie', 'superficie_prec', 'production_prec', 'baisse_forte']
os.makedirs('data/prepare', exist_ok=True)
train[cols].to_csv('data/prepare/train.csv', index=False)   # sortie 1
test[cols].to_csv('data/prepare/test.csv', index=False)     # sortie 2
json.dump({'seuil_variation_pct': round(seuil, 3)},
          open('data/prepare/seuil.json', 'w'))              # sortie 3
print('preparation :', len(train), 'train /', len(test), 'test | seuil =', round(seuil, 3), '%')
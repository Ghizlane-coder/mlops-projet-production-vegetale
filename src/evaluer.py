import os
import json
import joblib
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (f1_score, precision_score, recall_score,
                             roc_auc_score, ConfusionMatrixDisplay)
test = pd.read_csv('data/prepare/test.csv')
X, y = test.drop(columns='baisse_forte'), test['baisse_forte']
modele = joblib.load('models/model.pkl')
pred, proba = modele.predict(X), modele.predict_proba(X)[:, 1]
mets = {'f1': round(f1_score(y, pred), 4),
        'precision': round(precision_score(y, pred), 4),
        'recall': round(recall_score(y, pred), 4),
        'roc_auc': round(roc_auc_score(y, proba), 4)}
os.makedirs('reports', exist_ok=True)
json.dump(mets, open('reports/metrics.json', 'w'), indent=2)
ConfusionMatrixDisplay.from_predictions(y, pred)
plt.savefig('reports/confusion.png', dpi=110, bbox_inches='tight')
print('evaluation :', mets)
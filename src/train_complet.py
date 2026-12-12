import sys
import os
import json
import subprocess
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (f1_score, precision_score, recall_score,
                             roc_auc_score, ConfusionMatrixDisplay)
n_estimators, max_depth = int(sys.argv[1]), int(sys.argv[2])
mlflow.set_tracking_uri('http://127.0.0.1:5000')
mlflow.set_experiment('production-registre')
os.makedirs('reports', exist_ok=True)
train = pd.read_csv('data/prepare/train.csv')
test = pd.read_csv('data/prepare/test.csv')
Xtr, ytr = train.drop(columns='baisse_forte'), train['baisse_forte']
Xte, yte = test.drop(columns='baisse_forte'), test['baisse_forte']
with mlflow.start_run(run_name=f'rf-{n_estimators}-{max_depth}'):
    m = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth,
                               random_state=42).fit(Xtr, ytr)
    pred, proba = m.predict(Xte), m.predict_proba(Xte)[:, 1]
    # 1) parametres et metriques
    mlflow.log_params({'n_estimators': n_estimators, 'max_depth': max_depth})
    mlflow.log_metrics({'f1': f1_score(yte, pred),
                        'precision': precision_score(yte, pred),
                        'recall': recall_score(yte, pred),
                        'roc_auc': roc_auc_score(yte, proba)})
    # 2) tags de tracabilite : qui, quel code, quelles donnees
    commit = subprocess.getoutput('git rev-parse --short HEAD')
    mlflow.set_tags({'auteur': 'Ghizlane',                 # <-- a remplacer
                     'commit': commit,
                     'jeu_de_donnees': 'production vegetale v1 (data.gov.ma)'})
    # 3) artefact 1 : matrice de confusion
    ConfusionMatrixDisplay.from_predictions(yte, pred)
    plt.savefig('reports/confusion.png', dpi=110, bbox_inches='tight')
    mlflow.log_artifact('reports/confusion.png')
    # 4) artefact 2 : importance des variables
    imp = {c: float(round(v, 4)) for c, v in zip(Xtr.columns, m.feature_importances_)}
    json.dump(imp, open('reports/importances.json', 'w'), indent=2)
    mlflow.log_artifact('reports/importances.json')
    # 5) le modele, avec sa signature (deduite de l'exemple) et son environnement
    mlflow.sklearn.log_model(m, name='model', input_example=Xte.head(3),
                             skops_trusted_types=['sklearn.tree._tree.Tree'])
    print('F1 =', round(f1_score(yte, pred), 4))
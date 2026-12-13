import time
import pandas as pd
import mlflow
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
train = pd.read_csv('data/prepare/train.csv')
test = pd.read_csv('data/prepare/test.csv')
Xtr, ytr = train.drop(columns='baisse_forte'), train['baisse_forte']
Xte, yte = test.drop(columns='baisse_forte'), test['baisse_forte']
modeles = {
    'reference-logistique': LogisticRegression(max_iter=5000),   # le modele simple
    'manuel-rf-300-8': RandomForestClassifier(n_estimators=300,  # reglage du pipeline
                                              max_depth=8, random_state=42),
}
mlflow.set_tracking_uri('http://127.0.0.1:5000')
mlflow.set_experiment('production-automl')
for nom, m in modeles.items():
    t0 = time.time()
    m.fit(Xtr, ytr)
    duree = round(time.time() - t0, 2)
    f1 = round(f1_score(yte, m.predict(Xte)), 4)
    with mlflow.start_run(run_name=nom):
        mlflow.log_params({'outil': 'scikit-learn', 'approche': nom})
        mlflow.log_metrics({'f1': f1, 'duree_s': duree})
    print(f'{nom:22s} F1 = {f1} (entrainement : {duree} s)')
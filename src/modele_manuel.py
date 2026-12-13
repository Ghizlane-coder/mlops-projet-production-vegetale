import time
from pathlib import Path
import joblib
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
train = pd.read_csv('data/prepare/train.csv')
test = pd.read_csv('data/prepare/test.csv')
Xtr, ytr = train.drop(columns='baisse_forte'), train['baisse_forte']
Xte, yte = test.drop(columns='baisse_forte'), test['baisse_forte']
t0 = time.time()
modele = RandomForestClassifier(n_estimators=300, max_depth=8,
                                random_state=42).fit(Xtr, ytr)
duree = round(time.time() - t0, 1)
f1 = round(f1_score(yte, modele.predict(Xte)), 4)
Path('models').mkdir(exist_ok=True)
joblib.dump(modele, 'models/model_manuel.pkl')
print('modele manuel : F1 =', f1, '| entrainement', duree, 's')
mlflow.set_tracking_uri('http://127.0.0.1:5000')
mlflow.set_experiment('production-deploiement')
with mlflow.start_run(run_name='manuel-rf-300-8'):
    mlflow.log_params({'outil': 'scikit-learn', 'n_estimators': 300, 'max_depth': 8})
    mlflow.log_metrics({'f1': f1, 'duree_entrainement_s': duree})
    info = mlflow.sklearn.log_model(
        modele, name='model', input_example=Xte.head(3),
        registered_model_name='production-manuel',
        skops_trusted_types=['sklearn.tree._tree.Tree'])
print('enregistre : production-manuel, version', info.registered_model_version)
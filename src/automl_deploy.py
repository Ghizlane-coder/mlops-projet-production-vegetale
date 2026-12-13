import time
from pathlib import Path
import joblib
import pandas as pd
import mlflow
import mlflow.sklearn
from flaml import AutoML
from sklearn.metrics import f1_score
BUDGET = 90                                         # secondes
train = pd.read_csv('data/prepare/train.csv')
test = pd.read_csv('data/prepare/test.csv')
Xtr, ytr = train.drop(columns='baisse_forte'), train['baisse_forte']
Xte, yte = test.drop(columns='baisse_forte'), test['baisse_forte']
Path('reports').mkdir(exist_ok=True)
Path('models').mkdir(exist_ok=True)
automl = AutoML()
t0 = time.time()
automl.fit(Xtr, ytr, task='classification', metric='f1', time_budget=BUDGET,
           seed=42, verbose=0, log_file_name='reports/flaml_tp5.log')
duree = round(time.time() - t0, 1)
modele = automl.model.estimator     # lightgbm, xgboost ou scikit-learn selon la famille
f1_flaml = round(f1_score(yte, automl.predict(Xte)), 4)
f1_modele = round(f1_score(yte, modele.predict(Xte)), 4)
print('famille retenue :', automl.best_estimator, '| classe :', type(modele).__name__)
print('F1 (objet FLAML) :', f1_flaml)
print('F1 (modele exporte):', f1_modele, ' <- doit etre identique')
joblib.dump(modele, 'models/model_automl.pkl')      # copie locale (taille)
mlflow.set_tracking_uri('http://127.0.0.1:5000')
mlflow.set_experiment('production-deploiement')
with mlflow.start_run(run_name=f'automl-{BUDGET}s'):
    mlflow.log_params({'outil': 'flaml', 'budget_s': BUDGET,
                       'famille': automl.best_estimator})
    mlflow.log_params({f'cfg_{k}': v for k, v in automl.best_config.items()})
    mlflow.log_metrics({'f1': f1_modele, 'duree_recherche_s': duree})
    mlflow.log_artifact('reports/flaml_tp5.log')
    info = mlflow.sklearn.log_model(
        modele, name='model', input_example=Xte.head(3),
        registered_model_name='production-automl',
        serialization_format='cloudpickle')
print('enregistre : production-automl, version', info.registered_model_version)
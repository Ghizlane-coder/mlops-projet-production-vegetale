import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient
mlflow.set_tracking_uri('http://127.0.0.1:5000')
NOM, ALIAS = 'baisse', 'production'
VERSION = MlflowClient().get_model_version_by_alias(NOM, ALIAS)   # numero + run d'origine
m = mlflow.sklearn.load_model(f'models:/{NOM}@{ALIAS}')           # la foret du registre
train = pd.read_csv('data/prepare/train.csv')
test = pd.read_csv('data/prepare/test.csv')
Xtr, ytr = train.drop(columns='baisse_forte'), train['baisse_forte']
Xte, yte = test.drop(columns='baisse_forte'), test['baisse_forte']
X = Xtr
# Deux cas de reference (adaptez les valeurs a vos donnees : etape 1.5, Xtr.describe())
CAS = pd.DataFrame([{'annee': 2022, 'superficie': 80000.0,            # REFERENCE : annee seche,
                     'superficie_prec': 90000.0,                      # superficie en recul
                     'production_prec': 180000.0}])
CAS_SUR = pd.DataFrame([{'annee': 2019, 'superficie': 80000.0,        # annee normale,
                         'superficie_prec': 80000.0,                  # superficie stable
                         'production_prec': 180000.0}])
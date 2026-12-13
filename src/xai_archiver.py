import json
import yaml
import mlflow
from mlflow import MlflowClient
from xai_commun import VERSION, NOM
ticket = yaml.safe_load(open('data/production.csv.dvc', encoding='utf-8'))['outs'][0]
fichiers = ['reports/importance.json', 'reports/permutation.png',
            'reports/shap_importance.json', 'reports/shap_global.png',
            'reports/shap_local_risque.png', 'reports/shap_local_sur.png']
mlflow.set_experiment('production-xai')
with mlflow.start_run(run_name=f'explications-{NOM}-v{VERSION.version}'):
    mlflow.set_tags({'modele': NOM, 'modele_version': VERSION.version,
                     'modele_run': VERSION.run_id, 'donnees_md5': ticket['md5']})
    for f in fichiers:
        mlflow.log_artifact(f)
    imp = json.load(open('reports/shap_importance.json'))
    mlflow.log_metrics({f'shap_{k}': v for k, v in imp.items()})
print('explications archivees pour', NOM, 'version', VERSION.version)
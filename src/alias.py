import mlflow
from mlflow import MlflowClient
mlflow.set_tracking_uri('http://127.0.0.1:5000')
c = MlflowClient()
c.set_registered_model_alias('baisse', 'staging', 2)      # v2 en pre-production
c.set_registered_model_alias('baisse', 'production', 1)   # v1 en production
c.update_model_version('baisse', 1,
                       description='Validee par l equipe : meilleur F1 sur le test')
for a in ['staging', 'production']:
    v = c.get_model_version_by_alias('baisse', a)
    print(a, '-> version', v.version)
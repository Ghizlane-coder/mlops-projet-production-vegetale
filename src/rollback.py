import mlflow
import pandas as pd
from mlflow import MlflowClient
mlflow.set_tracking_uri('http://127.0.0.1:5000')
c = MlflowClient()
# produit de reference (valeurs a remplacer : voir etape 1.5)
X = pd.DataFrame([{'annee': 2022, 'superficie': 80000.0,            # REFERENCE
                   'superficie_prec': 90000.0, 'production_prec': 180000.0}])
def servi():
    # le code "client" est toujours le meme : il charge l'alias, jamais un numero
    v = c.get_model_version_by_alias('baisse', 'production').version
    m = mlflow.pyfunc.load_model('models:/baisse@production')
    print('alias production -> version', v,
          '| run', str(m.metadata.run_id)[:8], '| prediction', m.predict(X))
print('--- etat initial')
servi()
c.set_registered_model_alias('baisse', 'production', 2)   # on promeut la v2
print('--- apres promotion de la v2')
servi()
c.set_registered_model_alias('baisse', 'production', 1)   # retour arriere
print('--- apres retour arriere vers la v1')
servi()
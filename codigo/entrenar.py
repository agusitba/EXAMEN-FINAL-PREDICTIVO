"""Entrena el modelo final (XGBoost tuneado) con todo el set de train y lo guarda en modelo_final.joblib.

Uso:  python entrenar.py      (con el CSV del Findex y particion.csv en la misma carpeta)
"""
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier
from features import cargar_datos, separar

SEED = 42
PARAMS = dict(n_estimators=950, learning_rate=0.02022860164987559, max_depth=3,
              min_child_weight=2.246353588162645, subsample=0.9281358152796367,
              colsample_bytree=0.30309623365822125, reg_lambda=0.4938908964515656,
              gamma=1.3624785188519286)

la = cargar_datos()
Xtr, ytr, _ = separar(la, 'train')
modelo = make_pipeline(
    ColumnTransformer([('pais', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['pais'])],
                      remainder='passthrough'),
    XGBClassifier(**PARAMS, n_jobs=4, random_state=SEED, eval_metric='auc'))
modelo.fit(Xtr, ytr)
joblib.dump(modelo, 'modelo_final.joblib')
print(f'Modelo entrenado con {len(Xtr)} filas ({ytr.mean():.3%} positivos) y guardado en modelo_final.joblib')

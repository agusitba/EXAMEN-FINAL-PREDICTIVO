"""Aplica el modelo final a los datos de test y guarda predicciones_test.csv.

Uso:  python predecir.py      (requiere modelo_final.joblib generado por entrenar.py)
"""
import joblib
import pandas as pd
from sklearn.metrics import roc_auc_score
from features import cargar_datos, separar

la = cargar_datos()
Xte, yte, ids = separar(la, 'test')
modelo = joblib.load('modelo_final.joblib')
p = modelo.predict_proba(Xte)[:, 1]
pd.DataFrame({'wpid_random': ids, 'pais': Xte.pais, 'prob_credito_formal': p, 'credito_formal_real': yte}) \
  .to_csv('predicciones_test.csv', index=False)
print(f'{len(p)} predicciones guardadas en predicciones_test.csv | AUC test = {roc_auc_score(yte, p):.4f}')

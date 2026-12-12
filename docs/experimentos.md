# Examen final – registro de experimentos (crédito formal, Findex 2025 LatAm)

| # | Notebook | Qué | AUC CV (train) | AUC test |
|---|---|---|---|---|
| 01 | eda_01_credito_formal.ipynb | EDA + chequeo rápido de señal (HistGB, CV sobre todo el dataset) | 0,69 a 0,76 según bloque de features | – |
| 02 | 02_metrica_particion_baseline.ipynb | Partición 80/20 + regla simple + logística baseline | regla 0,684 · logística 0,737 | logística 0,750 (solo referencia) |
| 03 | 03_comparacion_modelos.ipynb | 14 modelos sin tunear, CV 5×3 | mejor XGBoost 0,762; logística + spline 0,759; QDA/NB/kNN/árbol 0,71-0,72 | – |
| 05 | 05_evaluacion_test.ipynb + codigo/entrenar.py, predecir.py | Modelo final XGBoost tuneado, evaluación única en test | – | **0,767** (IC 95% 0,738-0,793); baseline 0,750 |
| 04 | 04_tuning.ipynb | Optuna 40 trials × 3 modelos + ensambles, re-evaluados con folds nuevos (5×3, semilla 7) | XGBoost tuneado 0,7626; ensamble de 3 0,7632; logística tuneada 0,7595 | – |

## 01 – EDA
**Motivación.** Ver si el perfil de una persona predice que tome crédito formal (`fin22a`) y qué variables pesan.
**Resultado.** 15.656 personas de 16 países, 9,7% positivos. Lo más fuerte es tener cuenta (14,2% contra 2,8%). También pesan cobrar el sueldo en cuenta, la educación, el ingreso, la edad (forma de U invertida) y las actividades online. Un HistGB sin tunear da AUC 0,69 con solo lo demográfico, 0,75 sumando la cuenta y 0,76 con todo.
**Conclusión.** Hay señal suficiente. Se decide (Agustin) que el target es crédito formal y que "tiene cuenta" entra como feature.

## 02 – Métrica, partición y baseline
**Decisiones.**
- La métrica es el AUC-ROC, porque el uso es ordenar a quién ofrecer. Como complementos se reportan el PR-AUC y la captura en el top 20%.
- Se separa un test del 20% estratificado por país × target (semilla 42) y se guarda en `particion.csv`.
- La selección de modelos se hace con CV estratificada de 5 folds en train.

**Resultado.** La regla "cuenta + quintil" da 0,684. La logística con país one-hot y 7 variables demográficas más cuenta da 0,737 en CV y 0,750 en test.
**Conclusión.** La logística es el baseline a superar.

## 03 – Comparación de familias de modelos
**Motivación.** Ver qué tipo de modelo aprovecha mejor el perfil.
**Qué se hizo.** 14 modelos de lo visto en la materia y de boosting, todos con las 29 features (salvo el baseline), evaluados con CV 5×3 en train.
**Resultado.** Hay una meseta en 0,75-0,76: XGBoost 0,762, LightGBM 0,760 y la logística con spline de edad 0,759, con diferencias de ±0,004 contra el mejor. QDA, Naive Bayes, kNN y un árbol solo quedan en 0,71-0,72. Pasar de 8 a 29 features suma más (+0,015 en la logística) que cambiar de algoritmo.
**Conclusión.** Se tunean XGBoost, LightGBM y la logística.

## 04 – Tuning
**Qué se hizo.** Optuna (TPE, 40 trials, CV 5 folds con semilla 42) para cada modelo. Después, re-evaluación con folds nuevos (5×3, semilla 7) contra las versiones sin tunear y contra ensambles por promedio de rankings.
**Resultado.** XGBoost tuneado da 0,7626 (+0,0014 contra sin tunear) y LightGBM tuneado 0,7618. La logística tuneada (L1, C≈9,6, spline de 8 nodos, sin interacciones) da 0,7595. El ensamble de los 3 da 0,7632 y el de logística + XGBoost 0,7629, con diferencias contra XGBoost solo de 0,0005 ± 0,0016, que son ruido.
**Conclusión.** El candidato final es XGBoost tuneado, porque es más simple que el ensamble y está empatado con él. La logística es la alternativa interpretable, 0,003 abajo.

## 05 – Modelo final y evaluación en test
**Decisión (Agustin).** El modelo final es XGBoost tuneado.
**Código.** `codigo/features.py` + `entrenar.py` (entrena con todo train y guarda `modelo_final.joblib`) + `predecir.py` (genera `predicciones_test.csv` e imprime el AUC). Entrenar dos veces da un modelo idéntico (mismo md5) y las mismas predicciones.
**Resultado en test.**
- AUC 0,767 (IC bootstrap 0,738-0,793), contra 0,750 de la logística baseline (mejora +0,016, IC 0,001-0,031). PR-AUC 0,278.
- El decil top tiene 32% de positivos (lift 3,3×). El top 20% captura el 50% de los positivos. Buena calibración (9,6% predicho contra 9,7% real).
- SHAP: cuenta, país y edad son lo más importante.
- El AUC por país es ruidoso. Argentina da 0,49 en test (18 positivos), pero 0,69 en CV dentro de train.
**Conclusión.** El modelo generaliza igual que en CV y sirve para priorizar a quién ofrecer crédito. Su principal limitación es la poca muestra por país.

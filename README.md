# Propensión a crédito formal en América Latina

Examen final · Análisis Predictivo · ITBA

Modelo que estima, a partir del perfil de una persona, la probabilidad de que haya tomado un **crédito formal** (banco o institución financiera) en los últimos 12 meses. El objetivo de negocio es decidir a quién ofrecerle crédito.

- **Datos:** Global Findex Database 2025 (Banco Mundial + Gallup, encuesta 2024). 15.656 personas de 16 países de América Latina y el Caribe, 29 features de perfil. Ver `data/LEEME.md` para descargarlo.
- **Target:** `fin22a` = 1 (9,7% de positivos).
- **Métrica:** AUC-ROC. Test fijo del 20% estratificado por país × target (`codigo/particion.csv`).
- **Modelo final:** XGBoost tuneado. AUC 0,763 en CV y **0,767 en test** (baseline logístico: 0,750).

## Estructura

| Carpeta | Contenido |
| --- | --- |
| `codigo/` | `entrenar.py` (entrena y guarda el modelo final), `predecir.py` (lo aplica a test), `features.py` (construcción de features, compartido), `requirements.txt`, `particion.csv`, y las salidas `modelo_final.joblib` y `predicciones_test.csv` |
| `notebooks/` | 01 EDA · 02 métrica, partición y baseline · 03 comparación de 14 modelos · 04 tuning con Optuna · 05 evaluación en test |
| `presentacion/` | Presentación del examen (PPTX y PDF) |
| `docs/experimentos.md` | Registro narrativo de todos los experimentos |
| `data/` | Instrucciones para descargar el dataset |

## Cómo reproducir

```bash
cd codigo
pip install -r requirements.txt
# copiar acá findex_microdata_2025_labelled_update112425.csv (ver data/LEEME.md)
python entrenar.py     # genera modelo_final.joblib
python predecir.py     # genera predicciones_test.csv e imprime AUC test = 0.7665
```

Las notebooks necesitan en su misma carpeta el CSV del Findex y `particion.csv`; la 05 además usa `features.py` y `modelo_final.joblib` de `codigo/`.

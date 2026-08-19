# Vehicle Insurance Claim Risk — OOF Ensemble

Pipeline de Machine Learning para estimar el riesgo de reclamación en seguros vehiculares utilizando el dataset de la competencia **Porto Seguro's Safe Driver Prediction**.

El proyecto aborda un problema de clasificación binaria altamente desbalanceado y se centra en tres aspectos:

1. **ingeniería de características para datos tabulares anonimizados**;
2. **validación Out-of-Fold (OOF) libre de target leakage**;
3. **ensembles de modelos de boosting evaluados con Gini normalizado**.

El trabajo fue desarrollado originalmente como proyecto académico y posteriormente revisado como versión de portafolio con controles metodológicos más estrictos.

## Problema

La variable objetivo `target` indica si un asegurado presenta una reclamación:

- `0`: no presenta reclamación;
- `1`: presenta reclamación.

La clase positiva representa aproximadamente **3.64 %** del conjunto de entrenamiento, por lo que accuracy no es una métrica adecuada para evaluar el ranking de riesgo.

La métrica principal es el **Gini normalizado**:

```text
Gini = 2 × ROC-AUC - 1
```

## Dataset

Se utiliza **Porto Seguro's Safe Driver Prediction**, dataset público distribuido mediante Kaggle para su competencia homónima.

Las variables se encuentran anonimizadas y se agrupan mediante su nomenclatura:

- `ps_ind_*`: características individuales;
- `ps_reg_*`: características regionales;
- `ps_car_*`: características asociadas al vehículo;
- `ps_calc_*`: variables de cálculo interno;
- `*_cat`: variables categóricas;
- `*_bin`: variables binarias.

Los valores faltantes se representan mediante `-1`.

Los archivos de datos **no se incluyen en este repositorio**. Consulta `data/README.md` para reproducir el análisis.

## Metodología

### Feature engineering

El pipeline incorpora:

- reducción de memoria;
- conservación de `-1` como señal potencial de missingness;
- conteo total de valores faltantes;
- conteos de faltantes por familia de variables;
- indicadores específicos de ausencia;
- One-Hot Encoding;
- `new_ind`, combinación de variables `ps_ind`;
- Count Encoding;
- Pairwise Count Encoding;
- Target Encoding OOF con smoothing.

### Control de leakage

La versión de portafolio endurece el preprocesamiento:

- `OneHotEncoder.fit()` utiliza exclusivamente `train`;
- las frecuencias de Count Encoding se calculan exclusivamente en `train`;
- categorías inéditas del test reciben comportamiento seguro mediante `handle_unknown` o frecuencia `0`;
- el Target Encoding se genera Out-of-Fold;
- la media global del Target Encoding se calcula dentro de cada fold de entrenamiento.

De este modo, el conjunto de test no participa en el aprendizaje del preprocesamiento.

## Modelos

Se evaluaron:

- LightGBM;
- XGBoost;
- Random Forest;
- variantes LightGBM con diferente regularización y tasa de aprendizaje.

LightGBM constituye la familia principal del pipeline debido a su rendimiento sobre datos tabulares de gran escala y matrices dispersas.

XGBoost y Random Forest se mantienen como modelos de comparación y fuentes potenciales de diversidad.

## Validación

El pipeline utiliza **Stratified K-Fold** y genera predicciones **Out-of-Fold (OOF)** para todas las observaciones del conjunto de entrenamiento.

Esto permite:

- medir el rendimiento sobre observaciones no utilizadas durante el entrenamiento del fold correspondiente;
- construir features OOF;
- comparar modelos;
- construir ensembles.

### Blending

Se comparan tres estrategias:

1. **Mean Blend:** promedio simple de probabilidades.
2. **Rank Average:** promedio de rankings.
3. **Weighted Blend:** combinación ponderada.

La versión revisada diferencia dos formas de evaluar el weighted blend:

- **Optimización global sobre OOF:** útil como referencia competitiva, pero su propia métrica OOF puede ser optimista porque los pesos se eligen sobre esas mismas predicciones.
- **Cross-fitted blend:** los pesos se optimizan sin utilizar las filas sobre las que posteriormente se evalúan. Esta es la métrica preferida para juzgar generalización del ensemble.

## Resultados del proyecto original

La ejecución original sobre **595,212 observaciones** produjo los siguientes resultados OOF:

| Pipeline | AUC OOF | Gini OOF |
|---|---:|---:|
| Blend OOF optimizado | 0.645588 | 0.291177 |
| Blend promedio | 0.645293 | 0.290587 |
| Rank average | 0.645268 | 0.290535 |
| LightGBM slow regularized | 0.644956 | 0.289913 |
| LightGBM regularized | 0.644779 | 0.289558 |
| LightGBM base sparse | 0.644435 | 0.288871 |
| LightGBM improved baseparams | 0.644338 | 0.288677 |
| XGBoost Hist | 0.642049 | 0.284098 |

La validación externa de Kaggle fue aproximadamente **0.29086 Gini**, frente a aproximadamente **0.29117 Gini OOF** en la implementación original.

La cercanía entre ambas métricas fue una señal favorable sobre el esquema de validación original.

> **Nota:** los resultados anteriores pertenecen a la ejecución original. La versión revisada cambia el ajuste de encoders y añade evaluación cross-fitted del blend; por ello debe reejecutarse para obtener sus métricas definitivas.

## Estructura

```text
vehicle-insurance-claim-risk-oof/
├── README.md
├── insurance_claim_risk_oof.ipynb
├── requirements.txt
├── .gitignore
├── data/
│   └── README.md
├── outputs/
└── figures/
```

## Reproducción

### 1. Preparar datos

Descarga los archivos oficiales de la competencia Porto Seguro's Safe Driver Prediction y coloca:

```text
data/train.csv
data/test.csv
```

### 2. Crear entorno

```bash
python -m venv .venv
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Windows:

```bash
.venv\Scripts\activate
```

### 3. Instalar dependencias

```bash
pip install -r requirements.txt
```

### 4. Ejecutar

```bash
jupyter notebook insurance_claim_risk_oof.ipynb
```

El notebook dispone de tres modos:

- `quick`: pruebas rápidas;
- `medium`: validación intermedia;
- `final`: entrenamiento completo y generación de submissions.

## Limitaciones

- Las variables están anonimizadas, por lo que la interpretación semántica de muchas features es limitada.
- La clase positiva representa una fracción pequeña del dataset.
- La optimización de ensembles sobre una única matriz OOF puede sobreajustar los pesos; por eso la versión revisada añade evaluación cross-fitted.
- El resultado de Kaggle no sustituye una validación temporal o externa en un entorno asegurador real.
- Gini/AUC evalúan ranking, no calibración de probabilidades.
- Un modelo real de pricing o underwriting requeriría análisis adicional de calibración, estabilidad, equidad, regulación y costo económico.

## Trabajo futuro

- CatBoost para manejo nativo de variables categóricas;
- calibración de probabilidades;
- análisis de estabilidad por folds y semillas;
- selección de variables;
- validación temporal si se dispone de fecha;
- evaluación de métricas económicas;
- comparación formal entre mean blend, rank average y blend cross-fitted.

## Tecnologías

- Python
- pandas
- NumPy
- SciPy
- scikit-learn
- LightGBM
- XGBoost
- Jupyter Notebook

## Autor

**Ismael Gerson Ramos Alvarez**  
Ingeniería Informática y de Sistemas  
Universidad Nacional de San Antonio Abad del Cusco — UNSAAC

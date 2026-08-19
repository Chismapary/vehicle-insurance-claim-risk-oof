# Data

Este proyecto utiliza los datos oficiales de la competencia:

**Porto Seguro's Safe Driver Prediction**

Fuente oficial en Kaggle:
https://www.kaggle.com/competitions/porto-seguro-safe-driver-prediction

El notebook espera encontrar localmente los siguientes archivos:

```text
data/train.csv
data/test.csv
```

Los datasets **no se incluyen en este repositorio**.

## Reproducción del análisis

Para ejecutar el proyecto:

1. Ingresa a la competencia oficial de Kaggle:
   https://www.kaggle.com/competitions/porto-seguro-safe-driver-prediction
2. Descarga los archivos de datos proporcionados por la competencia.
3. Extrae:

   * `train.csv`
   * `test.csv`
4. Coloca ambos archivos dentro de este directorio `data/`.
5. Ejecuta `insurance_claim_risk_oof.ipynb` desde el inicio.

La estructura esperada es:

```text
data/
├── README.md
├── train.csv
└── test.csv
```

## Nota sobre los datos

El dataset corresponde a la competencia **Porto Seguro's Safe Driver Prediction** y contiene variables anonimizadas asociadas a perfiles de asegurados y vehículos.

La variable objetivo `target` se encuentra únicamente en `train.csv`:

* `0`: no se registra una reclamación.
* `1`: se registra una reclamación.

Los valores faltantes se encuentran representados principalmente mediante `-1`.

Las variables utilizan una nomenclatura anonimizada como:

* `ps_ind_*`
* `ps_reg_*`
* `ps_car_*`
* `ps_calc_*`
* `*_cat`
* `*_bin`

Para más detalles sobre el origen, descripción y condiciones de uso de los datos, consulta directamente la página oficial de la competencia en Kaggle.
# Guía de ejecución – correr todo el análisis desde cero

Esta guía permite que cualquier integrante reproduzca el proyecto completo en su computador,
desde la descarga de los datos hasta las gráficas y tablas finales.

---

## 1. Requisitos

- Python 3.10 o superior (el proyecto se desarrolló con Python 3.14).
- Conexión a internet (solo para descargar el conjunto de datos).
- Cuenta de Kaggle (puede ser necesaria para la descarga, ver paso 3).

## 2. Estructura del proyecto

```
Proyecto3/
├── download_dataset.py        Descarga el conjunto de datos de Kaggle
├── common.py                  Funciones compartidas (carga, división train/test, rutas)
├── 01_EDA.py                  Paso 1 – Análisis exploratorio
├── 02_DC.py                   Paso 2 – Limpieza de datos
├── 03_RandomForest.py         Paso 3 – Clasificador 1: Random Forest
├── 04_LogisticRegresion.py    Paso 4 – Clasificador 2: Regresión Logística
├── 05_KMeans.py               Paso 5 – Agrupamiento: K-Means
├── 06_Comparison.py           Paso 6 – Comparación de las tres técnicas
├── data/                      Datos crudos y limpios (se genera)
├── figures/                   Todas las gráficas (se genera)
├── results/                   Métricas, predicciones y tablas (se genera)
└── docs/                      Guías (teoría, informe, presentación, esta guía)
```

`data/`, `figures/` y `results/` se crean solos al correr los scripts. `data/` y `env/`
están en `.gitignore`, así que quien clone el repositorio debe descargar los datos y crear su
entorno.

## 3. Preparación (una sola vez)

Todos los comandos se ejecutan **dentro de la carpeta `Proyecto3`**.

### 3.1 Crear y activar el entorno virtual

```fish
cd ~/Documents/Universidad/SistemasInteligentes/Proyecto3
python3 -m venv env
source env/bin/activate.fish        # fish
```

En bash/zsh: `source env/bin/activate`. En Windows (PowerShell): `env\Scripts\Activate.ps1`.

Cuando el entorno está activo, el prompt empieza con `(env)`. **Hay que activarlo en cada
terminal nueva.** Si ya existe la carpeta `env/`, solo se activa (no se vuelve a crear).

### 3.2 Instalar las librerías

```fish
pip install kagglehub pandas numpy scikit-learn scipy matplotlib seaborn
```

### 3.3 Credenciales de Kaggle (si la descarga las pide)

1. Entrar a kaggle.com → *Settings* → *API* → *Create New Token*. Se descarga `kaggle.json`.
2. Copiarlo a `~/.kaggle/kaggle.json`:

```fish
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

## 4. Ejecución, en este orden

Cada script depende de los archivos que generó el anterior. **El orden importa.**

| # | Comando | Tiempo aprox. | Necesita | Genera |
|---|---|---|---|---|
| 0 | `python download_dataset.py` | < 1 min | internet | `data/cardio_train.csv` |
| 1 | `python 01_EDA.py` | segundos | `data/cardio_train.csv` | `figures/01_*.png` |
| 2 | `python 02_DC.py` | segundos | `data/cardio_train.csv` | `data/cardio_clean.csv`, `data/cleaning_summary.csv`, `figures/02_*.png` |
| 3 | `python 03_RandomForest.py` | 1–3 min | `data/cardio_clean.csv` | `results/03_rf_*`, `figures/03_*.png` |
| 4 | `python 04_LogisticRegresion.py` | segundos | `data/cardio_clean.csv` | `results/04_lr_*`, `figures/04_*.png` |
| 5 | `python 05_KMeans.py` | < 1 min | `data/cardio_clean.csv` | `results/05_km_*`, `figures/05_*.png` |
| 6 | `python 06_Comparison.py` | < 1 min | `results/03_*`, `04_*`, `05_*` | `results/06_*`, `figures/06_*.png` |

Los pasos 3, 4 y 5 son independientes entre sí (solo necesitan el paso 2), pero el paso 6
necesita los tres.

Para correr todo de una vez (fish o bash), deteniéndose si algún paso falla:

```fish
python download_dataset.py && python 01_EDA.py && python 02_DC.py && python 03_RandomForest.py && python 04_LogisticRegresion.py && python 05_KMeans.py && python 06_Comparison.py
```

Si `data/cardio_train.csv` ya existe, se puede saltar `download_dataset.py`.

## 5. Cómo verificar que todo salió bien

Todos los scripts usan la semilla `RANDOM_STATE = 42`, así que los resultados deben coincidir
con estos valores (pueden variar en el último decimal con otra versión de scikit-learn):

| Paso | Qué revisar en la consola | Valor esperado |
|---|---|---|
| 1 | Filas | 70000 |
| 2 | Filas finales | 68565 (1,435 eliminadas, 2.05%) |
| 2 | Correlación de `ap_hi` después | 0.428 |
| 3 | Mejores parámetros | `max_depth=12, min_samples_leaf=50, n_estimators=100` |
| 3 | Exactitud / AUC | 0.7319 / 0.7995 |
| 4 | Mejor C | 0.1 |
| 4 | Exactitud / AUC | 0.7252 / 0.7888 |
| 5 | k elegido | 3 |
| 5 | Tasa de enfermedad por grupo (prueba) | 32.5% / 60.8% / 78.6% |
| 6 | Mensaje de verificación | `same for the 3 models: OK` |
| 6 | McNemar RF vs RL | p ≈ 0.0021 |

Al final deben existir:

- `figures/`: 6 gráficas `01_*`, 2 `02_*`, 3 `03_*`, 4 `04_*`, 3 `05_*`, 3 `06_*` (21 en total).
- `results/`: 3 archivos `03_*`, 4 `04_*`, 4 `05_*`, 4 `06_*` (15 en total).

## 6. Problemas frecuentes

| Error | Causa | Solución |
|---|---|---|
| `ModuleNotFoundError: No module named 'kagglehub'` (u otra librería) | El entorno no está activo o falta instalar | `source env/bin/activate.fish` y repetir el `pip install` del paso 3.2 |
| `error: externally-managed-environment` al usar pip | Se está usando el Python del sistema, no el del entorno | Activar el entorno (debe verse `(env)` en el prompt) |
| Error de autenticación al descargar | Faltan credenciales de Kaggle | Paso 3.3 |
| `FileNotFoundError: data/cardio_clean.csv` | No se corrió el paso 2 | Correr `python 02_DC.py` |
| `FileNotFoundError: results/0X_..._metrics.json` en el paso 6 | Falta correr el paso 3, 4 o 5 | Correr el script que falta |
| Cientos de `UserWarning: sklearn.utils.parallel.delayed...` | Diferencia de versiones entre scikit-learn y joblib | Inofensivo; los scripts 04 y 05 ya lo silencian. Para 03, agregar `warnings.filterwarnings("ignore", message=".*sklearn.utils.parallel.delayed.*")` tras los imports |
| `TypeError: ... from_predictions() got an unexpected keyword argument 'color'` en el paso 6 | Versión nueva de scikit-learn | Usar la versión de la gráfica ROC con `roc_curve` (ya corregida en el chat) |

## 7. Si se cambia algo

- **Se cambia una regla de limpieza (`02_DC.py`):** volver a correr los pasos 2 → 6.
- **Se cambia un modelo (03, 04 o 05):** volver a correr ese paso y luego el 6.
- **Se cambia `common.py`** (división, semilla, variables): volver a correr 3 → 6.
- Las gráficas y resultados se sobrescriben en cada ejecución, no hay que borrarlos a mano.

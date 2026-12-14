# Predicción de Dirección Diaria de Precios Cripto — Pipeline de Ciencia de Datos

## Descripción
Este proyecto implementa un pipeline modular de Ciencia de Datos de extremo a extremo para predecir la dirección diaria del precio de cierre (Sube = `1` / Baja = `0`) de criptomonedas a partir de series temporales históricas obtenidas desde la API de CoinGecko.

El flujo integra cuatro etapas encadenadas y reproducibles:

- **Ingesta (`src/ingestion.py` y `src/config.py`):** descarga precios, volúmenes y capitalización de mercado desde `api.coingecko.com` utilizando variables de entorno (`.env`), validación de parámetros, manejo de errores HTTP/conexión y almacenamiento del JSON crudo en `data/raw/`.

- **ETL e Ingeniería de Características (`src/preprocessing.py`):** normaliza series temporales con Polars y DuckDB y construye variables estacionarias y rezagadas sin precios absolutos ni fuga de datos (*data leakage*): retornos porcentuales (`1d`, `3d`, `7d`), ratios respecto a medias móviles (`SMA 7`, `SMA 14`, `SMA 21`), ratio y cambio porcentual de volumen (`7d`), volatilidad rodante (`7d`), `RSI 14` y rezagos ($t-1$, $t-2$).

- **Persistencia (`src/database.py`):** guarda el dataset procesado en SQLite (`data/processed/crypto_data.db`, tabla `crypto_daily_prices`) mediante SQLAlchemy 2.0 y permite consultarlo ordenadamente con DuckDB. En cada ejecución se recrea la tabla (`drop_all` / `create_all`) de forma intencional para evitar duplicados o residuos de corridas previas.

- **Entrenamiento y Evaluación ML (`src/train.py`):** consulta `crypto_daily_prices`, aplica un `Pipeline` de Scikit-Learn con imputación por mediana y `StandardScaler`, compara un modelo baseline (`LogisticRegression`) frente a un ensamble (`GradientBoostingClassifier`) mediante validación temporal (`TimeSeriesSplit`) y `GridSearchCV`, y exporta `models/modelo_final.pkl` junto con `models/metricas.json`.

### Estructura del proyecto
```text
proyecto-final-ml/
├── data/
│   ├── raw/                 # JSON crudo descargado desde CoinGecko API
│   └── processed/           # Dataset procesado (.parquet) y base SQLite (.db)
├── src/
│   ├── __init__.py
│   ├── config.py            # Rutas relativas y carga validada de variables de entorno
│   ├── ingestion.py         # Descarga desde CoinGecko con manejo de errores
│   ├── database.py          # Persistencia ORM (SQLAlchemy 2.0) y lectura con DuckDB
│   ├── preprocessing.py     # Limpieza, feature engineering estacionario y lags
│   └── train.py             # Comparación de modelos, TimeSeriesSplit y GridSearchCV
├── models/
│   ├── modelo_final.pkl     # Mejor modelo serializado
│   └── metricas.json        # Reporte completo de métricas y comparación
├── .env.example             # Plantilla de variables de entorno (sin credenciales)
├── .gitignore               # Exclusión de .env, .venv y archivos locales
├── requirements.txt         # Dependencias del proyecto
└── README.md                # Documentación del proyecto
```

## Instalación

1. Cloná el repositorio desde GitHub e ingresá al directorio del proyecto:
   ```powershell
   git clone https://github.com/rominaarndt/proyecto-final-ml.git
   cd proyecto-final-ml
   ```

2. Creá y activá el entorno virtual `.venv` en la raíz del repositorio:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(Si PowerShell bloquea la activación por política de ejecución en esa sesión, podés ejecutar `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` antes de activar `.venv`).*

3. Instalá las dependencias del proyecto desde `requirements.txt`:
   ```powershell
   pip install -r requirements.txt
   ```

## Configuración

1. Generá tu archivo `.env` local a partir de la plantilla `.env.example`:
   ```powershell
   Copy-Item .env.example .env
   ```

2. Abrí `.env` en tu editor y cargá las variables de entorno necesarias sin escribir claves reales dentro de `.env.example` ni en el código fuente:
   ```env
   COINGECKO_API_KEY=tu_clave_coingecko_aqui
   COIN_ID=bitcoin
   VS_CURRENCY=usd
   DAYS_HISTORY=180
   DATABASE_URL=sqlite:///data/processed/crypto_data.db
   ```
   - `COINGECKO_API_KEY`: tu clave de API de CoinGecko (mantenela solo en tu `.env` local; `.gitignore` excluye `.env` del repositorio).
   - `COIN_ID`: identificador del activo a consultar (por defecto `bitcoin`).
   - `VS_CURRENCY`: moneda de cotización (por defecto `usd`).
   - `DAYS_HISTORY`: cantidad de días históricos a solicitar (por defecto `180`).
   - `DATABASE_URL`: cadena de conexión a la base de datos SQLite local gestionada con SQLAlchemy 2.0.

## Uso

Con el entorno virtual `(.venv)` activo y posicionado en la raíz de `proyecto-final-ml`, ejecutá las etapas del pipeline en orden para que la salida de cada paso alimente al siguiente:

1. **Ingesta desde la API de CoinGecko** (lee las variables desde `.env` y guarda la respuesta cruda):
   ```powershell
   python src/ingestion.py
   ```

2. **Procesamiento, ingeniería de variables y persistencia en SQLite** (transforma con Polars/DuckDB y persiste en la base SQLite vía SQLAlchemy 2.0):
   ```powershell
   python src/preprocessing.py
   ```

3. **Entrenamiento y evaluación con validación temporal (`TimeSeriesSplit` + `GridSearchCV`)** (lee desde SQLite, entrena el pipeline de Scikit-Learn con `gap = 1` entre train y test, selecciona por `best_cv_f1` y exporta `models/modelo_final.pkl` y `models/metricas.json`):
   ```powershell
   python src/train.py
   ```

### Verificación final desde cero

Para comprobar que el flujo se reproduce sin errores desde una base limpia:

1. Eliminá los archivos generados localmente en `data/processed/` y `models/`:
   ```powershell
   Remove-Item data\processed\crypto_data.db, data\processed\crypto_preprocessed.parquet, models\modelo_final.pkl, models\metricas.json -ErrorAction SilentlyContinue
   ```

2. Ejecutá nuevamente las tres etapas en secuencia:
   ```powershell
   python src/ingestion.py
   python src/preprocessing.py
   python src/train.py
   ```

3. Verificá que se hayan regenerado `models/modelo_final.pkl` y `models/metricas.json` sin errores.

## Resultados

Evaluación sobre el conjunto de prueba cronológico final (**34 observaciones**, con separación `gap = 1` respecto al tramo de entrenamiento de **137 filas** sobre un total de **172**). La selección del modelo se realizó exclusivamente por validación cruzada temporal (`TimeSeriesSplit` + `GridSearchCV`) mediante **`best_cv_f1`**, resultando elegido **`GradientBoostingClassifier`** (`clf__learning_rate = 0.03`, `clf__max_depth = 2`, `clf__n_estimators = 100`, `clf__subsample = 0.8`) con `CV F1 = 0.5896` frente a `CV F1 = 0.5627` del baseline `LogisticRegression` (`clf__C = 0.1`, `clf__class_weight = None`).

| Métrica | Valor (`GradientBoostingClassifier` — Test, 34 filas) |
| :--- | :--- |
| **Mejor modelo seleccionado** | `GradientBoostingClassifier` (`criterio_seleccion = best_cv_f1`) |
| **CV F1-Score (`TimeSeriesSplit`)** | `0.5896` |
| **ROC-AUC (Test)** | `0.5368` |
| **F1-Score (Test)** | `0.4242` |
| **Accuracy (Test)** | `0.4412` |
| **Matriz de confusión (`[[TN, FP], [FN, TP]]`)** | `[[8, 11], [8, 7]]` |
| **Detalle completo (incluyendo `LogisticRegression` baseline)** | Ver `models/metricas.json` |

### Interpretación, limitaciones y próximos pasos
- **Lectura del desempeño:** `GradientBoostingClassifier` superó al baseline `LogisticRegression` en validación cruzada temporal (`CV F1 = 0.5896` vs. `0.5627`), pero en el conjunto de prueba cronológico (`34` filas, `44.12%` clase positiva) obtuvo `ROC-AUC = 0.5368`, `F1 = 0.4242` y `Accuracy = 0.4412` (mientras `LogisticRegression` alcanzó `F1 = 0.5714` y `ROC-AUC = 0.5088` en test). El desglose completo queda guardado en `models/metricas.json`.
- **Comparación frente a baselines y cautela:** Con una muestra de prueba reducida (`34` observaciones), purga de frontera (`gap = 1`) y una ventana histórica acotada (`180` días), las métricas reflejan una señal débil y un desempeño modesto frente a reglas simples (como predecir siempre la clase mayoritaria, `0.5588` de accuracy en test). Por ello, el modelo es un prototipo académico reproducible y no una señal financiera definitiva.
- **Próximos pasos:** Ampliar la ventana histórica (`DAYS_HISTORY=365` o superior), evaluar el umbral de clasificación y sumar variables de contexto o mercado.
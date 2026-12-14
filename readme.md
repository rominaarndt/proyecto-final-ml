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
└── README.md                # Documentación del 

## Resultados

Evaluación sobre el conjunto de prueba cronológico final (20% más reciente de la serie procesada). El modelo seleccionado por validación temporal (`TimeSeriesSplit` + `GridSearchCV`) fue **`GradientBoostingClassifier`** (`clf__learning_rate = 0.03`, `clf__max_depth = 2`, `clf__n_estimators = 100`, `clf__subsample = 0.8`), con `CV F1 = 0.5896` frente a `CV F1 = 0.5627` del baseline `LogisticRegression` (`clf__C = 0.1`, `clf__class_weight = None`).

| Métrica | Valor (`GradientBoostingClassifier` — Test) |
| :--- | :--- |
| **Mejor modelo seleccionado** | `GradientBoostingClassifier` |
| **CV F1-Score (`TimeSeriesSplit`)** | `0.5896` |
| **ROC-AUC (Test)** | `0.5526` |
| **F1-Score (Test)** | `0.4571` |
| **Detalle completo (Accuracy, Precision, Recall, Matriz de confusión y baseline)** | Ver `models/metricas.json` |

### Interpretación, limitaciones y próximos pasos
- **Lectura del desempeño:** En la corrida actual, `GradientBoostingClassifier` obtuvo la mejor métrica de validación cruzada temporal (`CV F1 = 0.5896`), con `ROC-AUC = 0.5526` y `F1-Score = 0.4571` en el conjunto de prueba cronológico (mientras que el baseline `LogisticRegression` registró `ROC-AUC = 0.4901` y `F1-Score = 0.5909` en prueba). El desglose completo de `accuracy`, `precision`, `recall`, `confusion_matrix` y comparación de ambos modelos queda guardado en `models/metricas.json`.
- **Comparación frente a baselines y cautela:** Al tratarse de series diarias de criptomonedas en una ventana acotada y con evaluación secuencial sin fuga de datos, la señal predictiva en prueba es moderada/débil (`ROC-AUC = 0.5526`), por lo que el modelo no debe tomarse como señal financiera definitiva sin mayor contexto ni validación más amplia.
- **Próximos pasos:** Ampliar la ventana histórica (`DAYS_HISTORY=365` o mayor), evaluar el umbral de decisión y sumar variables exógenas o de contexto de mercado.
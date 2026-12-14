import json
import logging
from pathlib import Path
import duckdb
import polars as pl
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import DATA_PROCESSED_DIR, DATA_RAW_DIR, get_settings
from database import save_processed_to_db

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Features estacionarias y rezagadas (evitamos precios absolutos directos)
FEATURE_COLS = [
    "retorno_pct",
    "retorno_3d",
    "retorno_7d",
    "ratio_sma_7",
    "ratio_sma_14",
    "ratio_sma_21",
    "ratio_vol_7d",
    "cambio_volumen_pct",
    "volatilidad_7d",
    "rsi_14",
    "lag1_retorno_pct",
    "lag2_retorno_pct",
    "lag1_rsi_14",
    "lag1_ratio_vol_7d",
]
TARGET_COL = "target_sube"


def build_scaler_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                FEATURE_COLS,
            )
        ],
        remainder="drop",
    )


def _pairs_to_daily(pairs: list, col_name: str) -> pl.DataFrame:
    df = pl.DataFrame({"ts": [x[0] for x in pairs], col_name: [x[1] for x in pairs]}).with_columns(
        pl.from_epoch("ts", time_unit="ms").dt.date().alias("fecha"),
        pl.col(col_name).cast(pl.Float64),
    )
    return (
        df.drop_nulls(subset=["fecha", col_name])
        .sort("ts")
        .group_by("fecha")
        .agg(pl.col(col_name).last().alias(col_name))
        .sort("fecha")
    )


def run_preprocessing(raw_path: Path, processed_path: Path, symbol: str) -> Path:
    if not raw_path.exists():
        raise FileNotFoundError(f"No se encontro {raw_path}. Ejecuta primero python src/ingestion.py.")

    with raw_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    df_base = (
        _pairs_to_daily(raw["prices"], "precio_cierre")
        .join(_pairs_to_daily(raw["total_volumes"], "volumen_24h"), on="fecha", how="inner")
        .join(_pairs_to_daily(raw["market_caps"], "market_cap"), on="fecha", how="inner")
        .sort("fecha")
        .with_columns(pl.lit(symbol.upper()).alias("simbolo"))
    )

    con = duckdb.connect(database=":memory:")
    con.register("serie_diaria", df_base.to_arrow())

    rel = con.sql("""
        WITH base_calc AS (
            SELECT
                fecha,
                simbolo,
                precio_cierre,
                volumen_24h,
                market_cap,
                (precio_cierre - LAG(precio_cierre, 1) OVER (ORDER BY fecha))
                    / NULLIF(LAG(precio_cierre, 1) OVER (ORDER BY fecha), 0) AS retorno_pct,
                (precio_cierre - LAG(precio_cierre, 3) OVER (ORDER BY fecha))
                    / NULLIF(LAG(precio_cierre, 3) OVER (ORDER BY fecha), 0) AS retorno_3d,
                (precio_cierre - LAG(precio_cierre, 7) OVER (ORDER BY fecha))
                    / NULLIF(LAG(precio_cierre, 7) OVER (ORDER BY fecha), 0) AS retorno_7d,
                (volumen_24h - LAG(volumen_24h, 1) OVER (ORDER BY fecha))
                    / NULLIF(LAG(volumen_24h, 1) OVER (ORDER BY fecha), 0) AS cambio_volumen_pct,
                LEAD(precio_cierre, 1) OVER (ORDER BY fecha) AS next_close
            FROM serie_diaria
        ),
        ventanas AS (
            SELECT
                fecha,
                simbolo,
                precio_cierre,
                volumen_24h,
                market_cap,
                retorno_pct,
                retorno_3d,
                retorno_7d,
                cambio_volumen_pct,
                next_close,
                AVG(precio_cierre) OVER (ORDER BY fecha ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS sma_7,
                AVG(precio_cierre) OVER (ORDER BY fecha ROWS BETWEEN 13 PRECEDING AND CURRENT ROW) AS sma_14,
                AVG(precio_cierre) OVER (ORDER BY fecha ROWS BETWEEN 20 PRECEDING AND CURRENT ROW) AS sma_21,
                AVG(volumen_24h) OVER (ORDER BY fecha ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS vol_sma_7,
                STDDEV_SAMP(retorno_pct) OVER (ORDER BY fecha ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS volatilidad_7d,
                AVG(CASE WHEN retorno_pct > 0 THEN retorno_pct ELSE 0.0 END)
                    OVER (ORDER BY fecha ROWS BETWEEN 13 PRECEDING AND CURRENT ROW) AS avg_gain_14,
                AVG(CASE WHEN retorno_pct < 0 THEN ABS(retorno_pct) ELSE 0.0 END)
                    OVER (ORDER BY fecha ROWS BETWEEN 13 PRECEDING AND CURRENT ROW) AS avg_loss_14
            FROM base_calc
        ),
        con_ratios AS (
            SELECT
                fecha,
                simbolo,
                precio_cierre,
                volumen_24h,
                market_cap,
                retorno_pct,
                retorno_3d,
                retorno_7d,
                (precio_cierre / NULLIF(sma_7, 0)) - 1.0 AS ratio_sma_7,
                (precio_cierre / NULLIF(sma_14, 0)) - 1.0 AS ratio_sma_14,
                (precio_cierre / NULLIF(sma_21, 0)) - 1.0 AS ratio_sma_21,
                volumen_24h / NULLIF(vol_sma_7, 0) AS ratio_vol_7d,
                cambio_volumen_pct,
                volatilidad_7d,
                CASE
                    WHEN avg_loss_14 = 0 THEN 100.0
                    ELSE 100.0 - (100.0 / (1.0 + (avg_gain_14 / avg_loss_14)))
                END AS rsi_14,
                CASE
                    WHEN next_close IS NULL THEN NULL
                    WHEN next_close > precio_cierre THEN 1
                    ELSE 0
                END AS target_sube
            FROM ventanas
        ),
        con_lags AS (
            SELECT
                *,
                LAG(retorno_pct, 1) OVER (ORDER BY fecha) AS lag1_retorno_pct,
                LAG(retorno_pct, 2) OVER (ORDER BY fecha) AS lag2_retorno_pct,
                LAG(rsi_14, 1) OVER (ORDER BY fecha) AS lag1_rsi_14,
                LAG(ratio_vol_7d, 1) OVER (ORDER BY fecha) AS lag1_ratio_vol_7d
            FROM con_ratios
        )
        SELECT
            CAST(fecha AS VARCHAR) AS fecha,
            simbolo,
            precio_cierre,
            volumen_24h,
            market_cap,
            retorno_pct,
            retorno_3d,
            retorno_7d,
            ratio_sma_7,
            ratio_sma_14,
            ratio_sma_21,
            ratio_vol_7d,
            cambio_volumen_pct,
            volatilidad_7d,
            rsi_14,
            lag1_retorno_pct,
            lag2_retorno_pct,
            lag1_rsi_14,
            lag1_ratio_vol_7d,
            target_sube
        FROM con_lags
        WHERE retorno_7d IS NOT NULL
          AND volatilidad_7d IS NOT NULL
          AND lag2_retorno_pct IS NOT NULL
          AND lag1_rsi_14 IS NOT NULL
          AND lag1_ratio_vol_7d IS NOT NULL
          AND target_sube IS NOT NULL
        ORDER BY fecha ASC
    """)
    df_final = pl.from_arrow(rel.to_arrow_table())
    con.close()

    save_processed_to_db(df_final)

    processed_path.parent.mkdir(parents=True, exist_ok=True)
    df_final.write_parquet(processed_path)
    logger.info("Dataset procesado guardado en %s (%d filas).", processed_path, df_final.height)
    return processed_path


def main() -> None:
    settings = get_settings()
    symbol = f"{settings['coin_id']}-{settings['vs_currency']}"
    raw_file = DATA_RAW_DIR / f"market_chart_{settings['coin_id']}_{settings['vs_currency']}.json"
    processed_file = DATA_PROCESSED_DIR / "crypto_preprocessed.parquet"
    run_preprocessing(raw_file, processed_file, symbol=symbol)


if __name__ == "__main__":
    main()

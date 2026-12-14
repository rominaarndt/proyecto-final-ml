import logging
from pathlib import Path
import duckdb
import polars as pl
from sqlalchemy import Column, Float, Integer, String, create_engine, inspect, text
from sqlalchemy.orm import declarative_base, Session

from config import get_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

Base = declarative_base()
TABLE_NAME = "crypto_daily_prices"


class CryptoDailyPrice(Base):
    __tablename__ = TABLE_NAME

    fecha = Column(String(20), primary_key=True)
    simbolo = Column(String(30), nullable=False, index=True)
    precio_cierre = Column(Float, nullable=False)
    volumen_24h = Column(Float, nullable=False)
    market_cap = Column(Float, nullable=False)
    retorno_pct = Column(Float, nullable=False)
    retorno_3d = Column(Float, nullable=False)
    retorno_7d = Column(Float, nullable=False)
    ratio_sma_7 = Column(Float, nullable=False)
    ratio_sma_14 = Column(Float, nullable=False)
    ratio_sma_21 = Column(Float, nullable=False)
    ratio_vol_7d = Column(Float, nullable=False)
    cambio_volumen_pct = Column(Float, nullable=False)
    volatilidad_7d = Column(Float, nullable=False)
    rsi_14 = Column(Float, nullable=False)
    lag1_retorno_pct = Column(Float, nullable=False)
    lag2_retorno_pct = Column(Float, nullable=False)
    lag1_rsi_14 = Column(Float, nullable=False)
    lag1_ratio_vol_7d = Column(Float, nullable=False)
    target_sube = Column(Integer, nullable=False)


def get_engine():
    settings = get_settings()
    db_url = settings["database_url"]
    if db_url.startswith("sqlite:///"):
        db_file = Path(db_url.replace("sqlite:///", "", 1))
        db_file.parent.mkdir(parents=True, exist_ok=True)
    return create_engine(db_url, future=True)


def save_processed_to_db(df: pl.DataFrame) -> int:
    rows = df.sort("fecha").to_dicts()
    engine = get_engine()
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)

    with Session(engine) as session:
        objs = [CryptoDailyPrice(**r) for r in rows]
        session.bulk_save_objects(objs)
        session.commit()

    logger.info("Guardadas %d filas en la tabla '%s'.", len(objs), TABLE_NAME)
    return len(objs)


def load_from_db_via_duckdb() -> pl.DataFrame:
    engine = get_engine()
    inspector = inspect(engine)
    if not inspector.has_table(TABLE_NAME):
        raise RuntimeError(f"La tabla '{TABLE_NAME}' no existe en la BD.")

    with engine.connect() as conn:
        result = conn.execute(text(f"SELECT * FROM {TABLE_NAME} ORDER BY fecha ASC"))
        records = [dict(row._mapping) for row in result]

    if not records:
        raise ValueError(f"La tabla '{TABLE_NAME}' esta vacia.")

    df_sql = pl.DataFrame(records)
    con = duckdb.connect(database=":memory:")
    con.register("tbl_crypto", df_sql.to_arrow())
    rel = con.sql("SELECT * FROM tbl_crypto ORDER BY fecha ASC")
    df_out = pl.from_arrow(rel.to_arrow_table())
    con.close()
    return df_out

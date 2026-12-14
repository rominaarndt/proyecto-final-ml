import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"

load_dotenv(BASE_DIR / ".env")


def get_settings() -> dict:
    raw_days = os.getenv("DAYS_HISTORY", "180").strip()
    try:
        days_history = int(raw_days)
    except ValueError as exc:
        raise ValueError(f"DAYS_HISTORY debe ser un numero entero valido, se recibio: '{raw_days}'") from exc

    if days_history <= 0:
        raise ValueError(f"DAYS_HISTORY debe ser mayor que 0, se recibio: {days_history}")

    return {
        "api_key": os.getenv("COINGECKO_API_KEY", "").strip(),
        "coin_id": os.getenv("COIN_ID", "bitcoin").strip().lower(),
        "vs_currency": os.getenv("VS_CURRENCY", "usd").strip().lower(),
        "days_history": days_history,
        "database_url": os.getenv(
            "DATABASE_URL",
            f"sqlite:///{(DATA_PROCESSED_DIR / 'crypto_data.db').as_posix()}",
        ).strip(),
    }

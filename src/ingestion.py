import json
import logging
from pathlib import Path
import requests

from config import DATA_RAW_DIR, get_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def _parse_positive_days(days: int | str) -> int:
    try:
        parsed_days = int(str(days).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Parametro 'days' invalido: '{days}'. Debe ser un entero.") from exc

    if parsed_days <= 0:
        raise ValueError(f"Parametro 'days' debe ser mayor que 0, se recibio: {parsed_days}.")
    return parsed_days


def fetch_coingecko_market_chart(
    coin_id: str,
    vs_currency: str,
    days: int | str,
    api_key: str = "",
    timeout: int = 20,
) -> dict:
    days_int = _parse_positive_days(days)
    url = f"https://api.coingecko.com/api/v3/coins/{coin_id}/market_chart"
    params = {"vs_currency": vs_currency, "days": days_int, "interval": "daily"}
    headers = {"Accept": "application/json"}
    if api_key and api_key != "tu_clave_coingecko_aqui":
        headers["x-cg-demo-api-key"] = api_key

    try:
        logger.info("Solicitando datos a CoinGecko (%s / %s, %d dias)...", coin_id, vs_currency, days_int)
        resp = requests.get(url, params=params, headers=headers, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        for campo in ("prices", "total_volumes", "market_caps"):
            if campo not in data or not data[campo]:
                raise ValueError(f"Respuesta invalida de CoinGecko: falta '{campo}'.")
        return data
    except requests.exceptions.Timeout:
        logger.error("Tiempo de espera agotado al consultar CoinGecko.")
        raise
    except requests.exceptions.RequestException as exc:
        logger.error("Error de conexion o HTTP en ingestion.py: %s", exc)
        raise
    except (ValueError, json.JSONDecodeError) as exc:
        logger.error("Error en formato de respuesta JSON: %s", exc)
        raise


def save_raw_json(payload: dict, raw_path: Path) -> Path:
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    with raw_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    logger.info("Datos crudos guardados en %s", raw_path)
    return raw_path


def main() -> None:
    settings = get_settings()
    raw_file = DATA_RAW_DIR / f"market_chart_{settings['coin_id']}_{settings['vs_currency']}.json"
    payload = fetch_coingecko_market_chart(
        coin_id=settings["coin_id"],
        vs_currency=settings["vs_currency"],
        days=settings["days_history"],
        api_key=settings["api_key"],
    )
    save_raw_json(payload, raw_file)


if __name__ == "__main__":
    main()

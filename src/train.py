import json
import logging
import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline

from config import MODELS_DIR
from database import load_from_db_via_duckdb
from preprocessing import FEATURE_COLS, TARGET_COL, build_scaler_preprocessor

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

GAP = 1
TEST_RATIO = 0.2


def _evaluar_estimador(nombre: str, grid: GridSearchCV, X_test, y_test) -> dict:
    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:, 1]

    roc_auc = float(roc_auc_score(y_test, y_proba)) if len(np.unique(y_test)) > 1 else None
    metrics = {
        "modelo": nombre,
        "best_params": grid.best_params_,
        "best_cv_f1": round(float(grid.best_score_), 4),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist(),
    }
    logger.info(
        "[%s] CV F1=%.4f | Test F1=%.4f | ROC-AUC=%.4f | Params=%s",
        nombre,
        metrics["best_cv_f1"],
        metrics["f1"],
        metrics["roc_auc"] if metrics["roc_auc"] is not None else -1.0,
        metrics["best_params"],
    )
    return metrics


def main() -> None:
    df = load_from_db_via_duckdb().sort("fecha")
    missing_cols = [c for c in FEATURE_COLS + [TARGET_COL] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Faltan columnas en el dataset: {missing_cols}")

    X = df.select(FEATURE_COLS).to_pandas()
    y = df.get_column(TARGET_COL).to_numpy()

    n_total = len(df)
    n_test = max(5, int(round(n_total * TEST_RATIO)))
    split_idx = n_total - n_test - GAP
    test_start_idx = split_idx + GAP

    if split_idx < 20 or (n_total - test_start_idx) < 5:
        raise ValueError(
            f"Cantidad insuficiente de registros ({n_total}) para division temporal con gap={GAP}."
        )

    X_train, X_test = X.iloc[:split_idx], X.iloc[test_start_idx:]
    y_train, y_test = y[:split_idx], y[test_start_idx:]

    n_splits = min(5, max(2, len(X_train) // 25))
    tscv = TimeSeriesSplit(n_splits=n_splits)

    # 1. Baseline: LogisticRegression
    pipe_lr = Pipeline(
        steps=[
            ("preprocessor", build_scaler_preprocessor()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    grid_lr = GridSearchCV(
        estimator=pipe_lr,
        param_grid={
            "clf__C": [0.01, 0.1, 1.0, 10.0],
            "clf__class_weight": [None, "balanced"],
        },
        cv=tscv,
        scoring="f1",
        n_jobs=-1,
    )
    grid_lr.fit(X_train, y_train)
    metrics_lr = _evaluar_estimador("LogisticRegression (Baseline)", grid_lr, X_test, y_test)

    # 2. Modelo de ensamble: GradientBoostingClassifier
    pipe_gb = Pipeline(
        steps=[
            ("preprocessor", build_scaler_preprocessor()),
            ("clf", GradientBoostingClassifier(random_state=42)),
        ]
    )
    grid_gb = GridSearchCV(
        estimator=pipe_gb,
        param_grid={
            "clf__n_estimators": [50, 100],
            "clf__learning_rate": [0.03, 0.05, 0.1],
            "clf__max_depth": [2, 3],
            "clf__subsample": [0.8, 1.0],
        },
        cv=tscv,
        scoring="f1",
        n_jobs=-1,
    )
    grid_gb.fit(X_train, y_train)
    metrics_gb = _evaluar_estimador("GradientBoostingClassifier", grid_gb, X_test, y_test)

    # Seleccion exclusivamente por mejor CV F1 (sin usar metricas de test)
    if metrics_gb["best_cv_f1"] > metrics_lr["best_cv_f1"]:
        best_grid = grid_gb
        best_metrics = metrics_gb
    else:
        best_grid = grid_lr
        best_metrics = metrics_lr

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "modelo_final.pkl"
    metrics_path = MODELS_DIR / "metricas.json"

    joblib.dump(best_grid.best_estimator_, model_path)

    report = {
        "n_total_filas": int(n_total),
        "gap_filas": int(GAP),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "criterio_seleccion": "best_cv_f1",
        "balance_test_clase_1_pct": round(float(np.mean(y_test) * 100.0), 2),
        "mejor_modelo": best_metrics["modelo"],
        "comparacion_modelos": {
            "logistic_regression": metrics_lr,
            "gradient_boosting": metrics_gb,
        },
        "best_params": best_metrics["best_params"],
        "best_cv_f1": best_metrics["best_cv_f1"],
        "accuracy": best_metrics["accuracy"],
        "precision": best_metrics["precision"],
        "recall": best_metrics["recall"],
        "f1": best_metrics["f1"],
        "roc_auc": best_metrics["roc_auc"],
        "confusion_matrix": best_metrics["confusion_matrix"],
    }

    metrics_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Mejor modelo guardado en %s y metricas en %s.", model_path, metrics_path)


if __name__ == "__main__":
    main()
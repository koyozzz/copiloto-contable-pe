"""CLI de producción del Módulo 1: Clasificador PCGE y Exportador CONCAR.

Flujo:
1. Carga compras de ``sire_purchases`` (con ``rubro`` desde ``companies``).
2. Entrena ``PCGEClassifier`` con los meses 1-9 (202601-202609) y guarda el modelo
   en ``data/models/pcge_classifier.joblib``.
3. Predice los meses 10-12 (202610-202612) y actualiza ``cuenta_gasto_sugerida``,
   ``cuenta_destino_pred``, ``confianza_modelo`` y ``estado_revision`` en SQLite.
4. Exporta el Excel de carga masiva CONCAR para la empresa ``20603378459``
   (Restaurante) del periodo ``202612`` e imprime el resumen completo.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.database import (
    DEFAULT_DB_PATH,
    connection_scope,
    ensure_sire_prediction_columns,
)
from src.export.concar_export import export_concar_compras
from src.ml.classifier.model import DEFAULT_MODEL_PATH, PCGEClassifier


def _configure_utf8_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")


def load_sire_dataframe(db_path: Path) -> pd.DataFrame:
    """Carga las compras de SQLite junto con el rubro de cada empresa."""
    with connection_scope(db_path) as conn:
        ensure_sire_prediction_columns(conn)
        rows = conn.execute(
            """
            SELECT
                sp.id,
                sp.company_ruc,
                c.rubro,
                sp.periodo,
                sp.fecha_emision,
                sp.tipo_cp,
                sp.serie,
                sp.numero,
                sp.ruc_proveedor,
                sp.razon_social_proveedor,
                sp.moneda,
                sp.tipo_cambio,
                sp.base_imponible,
                sp.igv,
                sp.otros_tributos,
                sp.total_cp,
                sp.glosa_items,
                sp.cuenta_gasto_final
            FROM sire_purchases sp
            JOIN companies c ON c.company_ruc = sp.company_ruc
            ORDER BY sp.fecha_emision, sp.id
            """
        ).fetchall()
    return pd.DataFrame([dict(r) for r in rows])


def update_predictions_in_db(
    db_path: Path,
    purchase_ids: pd.Series,
    preds_df: pd.DataFrame,
) -> int:
    """Actualiza las columnas de predicción en ``sire_purchases`` para meses 10-12."""
    records = [
        (
            str(row.cuenta_gasto_pred),
            str(row.cuenta_gasto_pred),
            str(row.cuenta_destino_pred),
            float(row.confianza),
            float(row.confianza),
            str(row.estado_revision),
            int(purchase_id),
        )
        for purchase_id, row in zip(purchase_ids, preds_df.itertuples(index=False))
    ]
    with connection_scope(db_path) as conn:
        ensure_sire_prediction_columns(conn)
        conn.executemany(
            """
            UPDATE sire_purchases
            SET cuenta_gasto_pred = ?,
                cuenta_gasto_sugerida = ?,
                cuenta_destino_pred = ?,
                confianza = ?,
                confianza_modelo = ?,
                estado_revision = ?
            WHERE id = ?
            """,
            records,
        )
    return len(records)


def run_pipeline(
    *,
    db_path: Path,
    model_path: Path,
    company_ruc: str,
    periodo: str,
    threshold: float,
    output_path: Path | None,
) -> None:
    df = load_sire_dataframe(db_path)
    if df.empty:
        raise RuntimeError(
            f"La tabla sire_purchases en {db_path} está vacía. Ejecuta primero run_seed.py."
        )

    mes = pd.to_datetime(df["fecha_emision"]).dt.month
    train_df = df[mes <= 9].copy()
    pred_df = df[mes >= 10].copy()

    if train_df.empty or pred_df.empty:
        raise RuntimeError(
            "Se requieren datos tanto de meses 1-9 (entrenamiento) como 10-12 (predicción)."
        )

    classifier = PCGEClassifier(threshold=threshold)
    classifier.train(train_df, target_col="cuenta_gasto_final")
    saved_model_path = classifier.save(model_path)

    loaded_classifier = PCGEClassifier.load(saved_model_path)
    preds = loaded_classifier.predict_with_confidence(pred_df, threshold=threshold)
    updated_count = update_predictions_in_db(db_path, pred_df["id"], preds)

    # Métricas globales de evaluación en meses 10-12
    y_true = pred_df["cuenta_gasto_final"].astype(str).to_numpy()
    y_pred = preds["cuenta_gasto_pred"].astype(str).to_numpy()
    mask_auto = (preds["estado_revision"] == "auto").to_numpy()
    total_pred = len(preds)
    auto_pred_count = int(mask_auto.sum())
    review_pred_count = total_pred - auto_pred_count

    acc_global = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    acc_auto = (
        accuracy_score(y_true[mask_auto], y_pred[mask_auto])
        if mask_auto.any()
        else 0.0
    )

    export_summary = export_concar_compras(
        company_ruc=company_ruc,
        periodo=periodo,
        db_path=db_path,
        output_path=output_path,
    )

    print("=" * 84)
    print("COPILOTO CONTABLE PE - MODULO 1 (PRODUCCION)")
    print("=" * 84)
    print(f"Base de datos SQLite      : {db_path}")
    print(f"Modelo guardado (joblib)  : {saved_model_path}")
    print(f"Registros entrenamiento   : {len(train_df):,} (meses 1-9)")
    print(f"Registros predichos       : {updated_count:,} (meses 10-12)")
    print(f"Umbral confianza ('auto') : {threshold:.0%}")

    print("\n1) EVALUACION GLOBAL CLASIFICADOR (MESES 10-12)")
    print("-" * 84)
    print(f"  Accuracy global         : {acc_global:.2%}")
    print(f"  F1-Score Macro          : {f1_macro:.2%}")
    print(
        f"  Facturas auto-aprobadas : {auto_pred_count:,} / {total_pred:,} "
        f"({auto_pred_count / total_pred:.1%}) | Precisión en auto: {acc_auto:.2%}"
    )
    print(
        f"  A revisión manual       : {review_pred_count:,} / {total_pred:,} "
        f"({review_pred_count / total_pred:.1%})"
    )

    cuadre_pen_ok = (
        abs(export_summary["total_debe_pen"] - export_summary["total_haber_pen"]) <= 0.01
    )
    cuadre_usd_ok = (
        abs(export_summary["total_debe_usd"] - export_summary["total_haber_usd"]) <= 0.01
    )
    estado_cuadre = "OK (Debe == Haber)" if (cuadre_pen_ok and cuadre_usd_ok) else "ERROR"

    print(f"\n2) RESUMEN EXPORTACION CONCAR ({company_ruc} - PERIODO {periodo})")
    print("-" * 84)
    print(f"  Archivo Excel generado  : {export_summary['excel_path']}")
    print(f"  Total facturas periodo  : {export_summary['total_facturas']:,}")
    print(f"  Auto-aprobadas (CONCAR) : {export_summary['auto_aprobadas']:,}")
    print(f"  Revisión manual         : {export_summary['revision_manual']:,}")
    print(f"  Asientos exportados     : {export_summary['asientos_generados']:,}")
    print(
        f"  Cuadre Debe == Haber    : {export_summary['asientos_cuadrados']:,} / "
        f"{export_summary['asientos_generados']:,} asientos cuadrados [{estado_cuadre}]"
    )
    print(f"  Líneas en ASIENTOS_CONCAR: {export_summary['lineas_contables']:,}")
    print(
        f"  Total Debe / Haber PEN  : {export_summary['total_debe_pen']:,.2f} / "
        f"{export_summary['total_haber_pen']:,.2f}"
    )
    print(
        f"  Total Debe / Haber USD  : {export_summary['total_debe_usd']:,.2f} / "
        f"{export_summary['total_haber_usd']:,.2f}"
    )
    print("=" * 84)


def main() -> None:
    _configure_utf8_stdout()
    parser = argparse.ArgumentParser(
        description=(
            "Entrena PCGEClassifier (meses 1-9), predice meses 10-12 en SQLite "
            "y exporta asientos CONCAR a Excel."
        )
    )
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--company-ruc", type=str, default="20603378459")
    parser.add_argument("--periodo", type=str, default="202612")
    parser.add_argument("--threshold", type=float, default=0.85)
    parser.add_argument("--output-path", type=Path, default=None)
    args = parser.parse_args()

    run_pipeline(
        db_path=args.db_path,
        model_path=args.model_path,
        company_ruc=args.company_ruc,
        periodo=args.periodo,
        threshold=args.threshold,
        output_path=args.output_path,
    )


if __name__ == "__main__":
    main()

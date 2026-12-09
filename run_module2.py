"""CLI de producción del Módulo 2: Conciliador Bancario + Yape + POS.

Flujo:
1. Ejecuta ``bank_enricher.py`` de forma idempotente para asegurar la tabla
   ``pos_sales``, ~350 tickets POS/Yape con sus abonos agrupados y ~80 cargos
   bancarios adicionales con detracciones (88%/90%) y comisiones/ITF.
2. Entrena ``BankReconciler`` (Motor A: LogisticRegression balanceada) con los
   meses 1-9 (2026-01 a 2026-09) y guarda el modelo en
   ``data/models/bank_reconciler.joblib``.
3. Concilia los meses 10-12 (2026-10 a 2026-12) combinando Motor A (asignación
   óptima 1 a 1 de CARGOs) y Motor B (lotes YAPE/PLIN/IZIPAY/NIUBIZ en ABONOs),
   actualizando ``sire_purchase_id`` y ``estado_conciliacion`` en SQLite.
4. Exporta el reporte Excel ``data/exports/conciliacion_bancaria_2026Q4.xlsx``
   con 3 hojas (``CONCILIADOS_1A1``, ``LOTES_YAPE_POS`` y
   ``PENDIENTES_REVISION``) e imprime el resumen completo en consola.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sqlite3
import sys
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.bank_enricher import enrich_database
from src.core.database import (
    DEFAULT_DB_PATH,
    connection_scope,
    ensure_pos_sales_table,
)
from src.ml.reconciler.model import DEFAULT_MODEL_PATH, BankReconciler

DEFAULT_EXPORT_PATH = (
    PROJECT_ROOT / "data" / "exports" / "conciliacion_bancaria_2026Q4.xlsx"
)

CONCILIADOS_1A1_COLS = [
    "Bank_ID",
    "Company_RUC",
    "Empresa",
    "Banco",
    "Fecha_Operacion",
    "Numero_Operacion",
    "Descripcion_Banco",
    "Moneda",
    "Monto_Banco",
    "SIRE_Purchase_ID",
    "Fecha_Emision",
    "Tipo_CP",
    "Comprobante",
    "RUC_Proveedor",
    "Razon_Social_Proveedor",
    "Total_CP",
    "Diff_Dias",
    "Diff_Monto_Abs",
    "Tipo_Cruce",
    "Probabilidad",
    "Estado_Conciliacion",
]

LOTES_YAPE_POS_COLS = [
    "Bank_ID",
    "Company_RUC",
    "Empresa",
    "Banco",
    "Canal",
    "Fecha_Abono",
    "Numero_Operacion",
    "Descripcion_Banco",
    "Cantidad_Tickets",
    "Tickets_IDs",
    "Comprobantes_POS",
    "Fecha_Venta_Inicio",
    "Fecha_Venta_Fin",
    "Suma_Bruta_POS",
    "Comision_Soles",
    "Comision_Pct",
    "Monto_Abono_Banco",
    "Diferencia_Neto",
    "Estado_Conciliacion",
]

PENDIENTES_REVISION_COLS = [
    "Categoria",
    "Company_RUC",
    "Empresa",
    "Origen_Tabla",
    "Registro_ID",
    "Fecha",
    "Referencia",
    "Descripcion_Detalle",
    "Moneda",
    "Monto_Banco",
    "SIRE_Purchase_ID_Sugerido",
    "Comprobante_Sugerido",
    "Proveedor_Sugerido",
    "Monto_CP",
    "Probabilidad_ML",
    "Estado_Conciliacion",
    "Motivo_Revision",
]


def _configure_utf8_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")


def _load_tables(
    db_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, str]]:
    with connection_scope(db_path) as conn:
        ensure_pos_sales_table(conn)
        companies_rows = conn.execute(
            "SELECT company_ruc, razon_social FROM companies"
        ).fetchall()
        company_names = {
            str(r["company_ruc"]): str(r["razon_social"]) for r in companies_rows
        }
        purchases = pd.read_sql("SELECT * FROM sire_purchases", conn)
        bank = pd.read_sql("SELECT * FROM bank_transactions", conn)
        pos_sales = pd.read_sql("SELECT * FROM pos_sales", conn)
    return purchases, bank, pos_sales, company_names


def _reset_q4_reconciliation_state(conn: sqlite3.Connection) -> None:
    """Restaura a PENDIENTE el estado Q4 para permitir re-ejecuciones limpias."""
    # Compras vinculadas previamente desde movimientos Q4 (incluye fin de sep -> oct)
    conn.execute(
        """
        UPDATE sire_purchases
        SET estado_conciliacion = 'PENDIENTE'
        WHERE fecha_emision >= '2026-10-01'
           OR id IN (
               SELECT sire_purchase_id
               FROM bank_transactions
               WHERE fecha_operacion >= '2026-10-01'
                 AND sire_purchase_id IS NOT NULL
           )
        """
    )
    conn.execute(
        """
        UPDATE bank_transactions
        SET sire_purchase_id = NULL,
            estado_conciliacion = 'PENDIENTE'
        WHERE fecha_operacion >= '2026-10-01'
        """
    )
    conn.execute(
        """
        UPDATE pos_sales
        SET estado_conciliacion = 'PENDIENTE',
            bank_transaction_id = NULL
        WHERE fecha_venta >= '2026-10-01'
           OR bank_transaction_id IN (
               SELECT id FROM bank_transactions WHERE fecha_operacion >= '2026-10-01'
           )
        """
    )


def _persist_q4_reconciliation(
    db_path: Path,
    cargos_matches: pd.DataFrame,
    pos_batches: pd.DataFrame,
) -> dict[str, int]:
    """Actualiza ``sire_purchase_id`` y ``estado_conciliacion`` en SQLite para Q4."""
    with connection_scope(db_path) as conn:
        ensure_pos_sales_table(conn)
        _reset_q4_reconciliation_state(conn)

        bank_updates = [
            (int(r.id_comp), str(r.estado_conciliacion), int(r.id_bank))
            for r in cargos_matches.itertuples(index=False)
        ]
        sire_updates = [
            (str(r.estado_conciliacion), int(r.id_comp))
            for r in cargos_matches.itertuples(index=False)
        ]
        if bank_updates:
            conn.executemany(
                """
                UPDATE bank_transactions
                SET sire_purchase_id = ?,
                    estado_conciliacion = ?
                WHERE id = ?
                """,
                bank_updates,
            )
            conn.executemany(
                """
                UPDATE sire_purchases
                SET estado_conciliacion = ?
                WHERE id = ?
                """,
                sire_updates,
            )

        abono_updates = [
            ("CONCILIADO_POS", int(r.id_bank))
            for r in pos_batches.itertuples(index=False)
        ]
        ticket_updates: list[tuple[str, int, int]] = []
        for r in pos_batches.itertuples(index=False):
            bank_id = int(r.id_bank)
            for tid in r.ticket_ids:
                ticket_updates.append(("CONCILIADO_POS", bank_id, int(tid)))

        if abono_updates:
            conn.executemany(
                """
                UPDATE bank_transactions
                SET estado_conciliacion = ?
                WHERE id = ?
                """,
                abono_updates,
            )
        if ticket_updates:
            conn.executemany(
                """
                UPDATE pos_sales
                SET estado_conciliacion = ?,
                    bank_transaction_id = ?
                WHERE id = ?
                """,
                ticket_updates,
            )

    return {
        "cargos_actualizados": len(bank_updates),
        "compras_actualizadas": len(sire_updates),
        "abonos_pos_actualizados": len(abono_updates),
        "tickets_pos_actualizados": len(ticket_updates),
    }


def _style_worksheet(
    ws: Worksheet,
    columns: list[str],
    numeric_formats: dict[str, str],
) -> None:
    header_fill = PatternFill(
        start_color="1F4E78", end_color="1F4E78", fill_type="solid"
    )
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    header_align = Alignment(horizontal="center", vertical="center")

    for col_idx in range(1, len(columns) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = header_align

    ws.freeze_panes = "A2"
    if ws.max_row >= 1 and columns:
        ws.auto_filter.ref = f"A1:{get_column_letter(len(columns))}{ws.max_row}"

    col_index_by_name = {name: idx for idx, name in enumerate(columns, start=1)}
    for col_name, num_fmt in numeric_formats.items():
        col_idx = col_index_by_name.get(col_name)
        if col_idx is None:
            continue
        for row_idx in range(2, ws.max_row + 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            if cell.value is not None and cell.value != "":
                cell.number_format = num_fmt

    for col_idx, col_name in enumerate(columns, start=1):
        max_len = len(col_name)
        for row_idx in range(2, ws.max_row + 1):
            val = ws.cell(row=row_idx, column=col_idx).value
            if val is not None:
                max_len = max(max_len, len(str(val)))
        ws.column_dimensions[get_column_letter(col_idx)].width = min(
            max(max_len + 3, 12), 52
        )


def export_reconciliation_excel(
    *,
    db_path: Path,
    output_path: Path,
    cargos_matches: pd.DataFrame,
    pos_batches: pd.DataFrame,
    company_names: dict[str, str],
) -> dict[str, Any]:
    """Exporta reporte Excel de 3 hojas para el cierre Q4 (meses 10-12)."""
    wb = Workbook()

    # ------------------------------------------------------------------
    # Hoja 1: CONCILIADOS_1A1 (CONCILIADO_AUTO)
    # ------------------------------------------------------------------
    ws_auto = wb.active
    ws_auto.title = "CONCILIADOS_1A1"
    ws_auto.append(CONCILIADOS_1A1_COLS)

    auto_df = (
        cargos_matches[cargos_matches["estado_conciliacion"] == "CONCILIADO_AUTO"]
        .sort_values(["fecha_operacion", "id_bank"])
        if not cargos_matches.empty
        else cargos_matches
    )
    for r in auto_df.itertuples(index=False):
        ws_auto.append(
            [
                int(r.id_bank),
                str(r.company_ruc),
                company_names.get(str(r.company_ruc), ""),
                str(r.banco),
                str(r.fecha_operacion),
                str(r.numero_operacion),
                str(r.descripcion),
                str(r.moneda),
                round(float(r.monto), 2),
                int(r.id_comp),
                str(r.fecha_emision),
                str(r.tipo_cp),
                str(r.cp_key),
                str(r.ruc_proveedor),
                str(r.razon_social_proveedor),
                round(float(r.total_cp), 2),
                int(r.diff_dias),
                round(float(r.diff_monto_abs), 2),
                str(r.tipo_cruce),
                round(float(r.probabilidad), 4),
                str(r.estado_conciliacion),
            ]
        )

    _style_worksheet(
        ws_auto,
        CONCILIADOS_1A1_COLS,
        {
            "Monto_Banco": "#,##0.00",
            "Total_CP": "#,##0.00",
            "Diff_Monto_Abs": "#,##0.00",
            "Probabilidad": "0.00%",
        },
    )

    # ------------------------------------------------------------------
    # Hoja 2: LOTES_YAPE_POS (CONCILIADO_POS)
    # ------------------------------------------------------------------
    ws_pos = wb.create_sheet(title="LOTES_YAPE_POS")
    ws_pos.append(LOTES_YAPE_POS_COLS)

    pos_df = (
        pos_batches.sort_values(["fecha_operacion", "id_bank"])
        if not pos_batches.empty
        else pos_batches
    )
    for r in pos_df.itertuples(index=False):
        ws_pos.append(
            [
                int(r.id_bank),
                str(r.company_ruc),
                company_names.get(str(r.company_ruc), ""),
                str(r.banco),
                str(r.canal),
                str(r.fecha_operacion),
                str(r.numero_operacion),
                str(r.descripcion),
                int(r.cantidad_tickets),
                ", ".join(str(tid) for tid in r.ticket_ids),
                ", ".join(str(ref) for ref in r.comprobantes_pos),
                str(r.fecha_venta_inicio),
                str(r.fecha_venta_fin),
                round(float(r.suma_bruta_pos), 2),
                round(float(r.comision_soles), 2),
                round(float(r.comision_pct), 4),
                round(float(r.monto_abono), 2),
                round(float(r.diferencia_neto), 2),
                str(r.estado_conciliacion),
            ]
        )

    _style_worksheet(
        ws_pos,
        LOTES_YAPE_POS_COLS,
        {
            "Suma_Bruta_POS": "#,##0.00",
            "Comision_Soles": "#,##0.00",
            "Comision_Pct": "0.00%",
            "Monto_Abono_Banco": "#,##0.00",
            "Diferencia_Neto": "#,##0.00",
        },
    )

    # ------------------------------------------------------------------
    # Hoja 3: PENDIENTES_REVISION
    # ------------------------------------------------------------------
    ws_rev = wb.create_sheet(title="PENDIENTES_REVISION")
    ws_rev.append(PENDIENTES_REVISION_COLS)

    revision_rows = 0
    # 3A. Cruces ML con probabilidad media (0.50 - 0.79 -> REVISION)
    rev_df = (
        cargos_matches[cargos_matches["estado_conciliacion"] == "REVISION"]
        .sort_values(["probabilidad", "fecha_operacion"], ascending=[False, True])
        if not cargos_matches.empty
        else cargos_matches
    )
    for r in rev_df.itertuples(index=False):
        ws_rev.append(
            [
                "CARGO_REVISION_ML",
                str(r.company_ruc),
                company_names.get(str(r.company_ruc), ""),
                "bank_transactions",
                int(r.id_bank),
                str(r.fecha_operacion),
                str(r.numero_operacion),
                str(r.descripcion),
                str(r.moneda),
                round(float(r.monto), 2),
                int(r.id_comp),
                str(r.cp_key),
                str(r.razon_social_proveedor),
                round(float(r.total_cp), 2),
                round(float(r.probabilidad), 4),
                "REVISION",
                f"Confianza media 0.50-0.79 ({r.tipo_cruce}, diff_dias={int(r.diff_dias)})",
            ]
        )
        revision_rows += 1

    # 3B. Pendientes remanentes en Q4 desde SQLite
    with connection_scope(db_path) as conn:
        pending_bank = conn.execute(
            """
            SELECT id, company_ruc, fecha_operacion, numero_operacion,
                   descripcion, moneda, tipo_movimiento, monto, estado_conciliacion
            FROM bank_transactions
            WHERE fecha_operacion >= '2026-10-01'
              AND estado_conciliacion = 'PENDIENTE'
            ORDER BY fecha_operacion, id
            """
        ).fetchall()
        for row in pending_bank:
            ws_rev.append(
                [
                    f"BANCO_{row['tipo_movimiento']}_PENDIENTE",
                    str(row["company_ruc"]),
                    company_names.get(str(row["company_ruc"]), ""),
                    "bank_transactions",
                    int(row["id"]),
                    str(row["fecha_operacion"]),
                    str(row["numero_operacion"]),
                    str(row["descripcion"]),
                    str(row["moneda"]),
                    round(float(row["monto"]), 2),
                    "",
                    "",
                    "",
                    "",
                    "",
                    str(row["estado_conciliacion"]),
                    "Movimiento bancario Q4 sin cruce >= 0.50",
                ]
            )
            revision_rows += 1

        pending_pos = conn.execute(
            """
            SELECT id, company_ruc, fecha_venta, canal, comprobante_ref,
                   monto_bruto, estado_conciliacion
            FROM pos_sales
            WHERE fecha_venta >= '2026-10-01'
              AND estado_conciliacion = 'PENDIENTE'
            ORDER BY fecha_venta, id
            """
        ).fetchall()
        for row in pending_pos:
            ws_rev.append(
                [
                    "POS_TICKET_PENDIENTE",
                    str(row["company_ruc"]),
                    company_names.get(str(row["company_ruc"]), ""),
                    "pos_sales",
                    int(row["id"]),
                    str(row["fecha_venta"]),
                    str(row["comprobante_ref"]),
                    f"Ticket {row['canal']} sin abono conciliado",
                    "PEN",
                    round(float(row["monto_bruto"]), 2),
                    "",
                    "",
                    "",
                    "",
                    "",
                    str(row["estado_conciliacion"]),
                    "Ticket POS/Yape Q4 pendiente de liquidación",
                ]
            )
            revision_rows += 1

        pending_sire = conn.execute(
            """
            SELECT id, company_ruc, fecha_emision, serie, numero,
                   razon_social_proveedor, moneda, total_cp,
                   COALESCE(anomaly_type, 'NORMAL') AS anomaly_type,
                   estado_conciliacion
            FROM sire_purchases
            WHERE fecha_emision >= '2026-10-01'
              AND bancarizado = 1
              AND estado_conciliacion = 'PENDIENTE'
            ORDER BY fecha_emision, id
            """
        ).fetchall()
        for row in pending_sire:
            cp_code = f"{row['serie']}-{row['numero']}"
            motivo = (
                f"Compra bancarizada sin cargo bancario ({row['anomaly_type']})"
                if row["anomaly_type"] != "NORMAL"
                else "Compra bancarizada Q4 pendiente de pago o conciliación"
            )
            ws_rev.append(
                [
                    "COMPRA_BANCARIZADA_PENDIENTE",
                    str(row["company_ruc"]),
                    company_names.get(str(row["company_ruc"]), ""),
                    "sire_purchases",
                    int(row["id"]),
                    str(row["fecha_emision"]),
                    cp_code,
                    f"Compra SIRE {cp_code}",
                    str(row["moneda"]),
                    "",
                    int(row["id"]),
                    cp_code,
                    str(row["razon_social_proveedor"]),
                    round(float(row["total_cp"]), 2),
                    "",
                    str(row["estado_conciliacion"]),
                    motivo,
                ]
            )
            revision_rows += 1

    _style_worksheet(
        ws_rev,
        PENDIENTES_REVISION_COLS,
        {
            "Monto_Banco": "#,##0.00",
            "Monto_CP": "#,##0.00",
            "Probabilidad_ML": "0.00%",
        },
    )

    resolved_out = Path(output_path)
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(resolved_out)

    return {
        "excel_path": resolved_out,
        "rows_conciliados_1a1": len(auto_df),
        "rows_lotes_yape_pos": len(pos_df),
        "rows_pendientes_revision": revision_rows,
    }


def run_pipeline(
    *,
    db_path: Path,
    model_path: Path,
    output_path: Path,
) -> None:
    # 1. Enriquecimiento idempotente
    enrich_summary = enrich_database(db_path=db_path)

    # 2. Restablecer estado Q4 si es re-ejecución, y cargar tablas
    with connection_scope(db_path) as conn:
        _reset_q4_reconciliation_state(conn)
    purchases_df, bank_df, pos_sales_df, company_names = _load_tables(db_path)

    p_dates = pd.to_datetime(purchases_df["fecha_emision"])
    b_dates = pd.to_datetime(bank_df["fecha_operacion"])

    # Entrenamiento estricto con meses 1-9 (sin fuga temporal)
    train_purchases = purchases_df[p_dates.dt.month <= 9].copy()
    train_bank = bank_df[b_dates.dt.month <= 9].copy()

    reconciler = BankReconciler()
    reconciler.train(train_purchases, train_bank)
    saved_model_path = reconciler.save(model_path)

    # Carga del artefacto persistido para inferencia Q4
    loaded_reconciler = BankReconciler.load(saved_model_path)

    # Conciliación de meses 10-12 (permite facturas de fin de sep en ventana [-2, +15])
    q4_bank = bank_df[b_dates.dt.month >= 10].copy()
    q4_candidate_purchases = purchases_df[p_dates >= pd.Timestamp("2026-09-15")].copy()

    eval_metrics = loaded_reconciler.evaluate_cargos(q4_candidate_purchases, q4_bank)
    recon_results = loaded_reconciler.reconcile(
        q4_candidate_purchases, q4_bank, pos_sales_df
    )
    cargos_matches = recon_results["cargos"]
    pos_batches = recon_results["pos_batches"]

    # 3. Actualizar SQLite
    db_updates = _persist_q4_reconciliation(db_path, cargos_matches, pos_batches)

    # 4. Exportar Excel Q4
    export_summary = export_reconciliation_excel(
        db_path=db_path,
        output_path=output_path,
        cargos_matches=cargos_matches,
        pos_batches=pos_batches,
        company_names=company_names,
    )

    # 5. Resumen completo en consola
    q4_pos_tickets_total = int(
        (pd.to_datetime(pos_sales_df["fecha_venta"]).dt.month >= 10).sum()
    )
    q4_abonos_total = int(
        (q4_bank["tipo_movimiento"].str.upper() == "ABONO").sum()
    )
    tickets_conciliados = (
        int(pos_batches["cantidad_tickets"].sum())
        if not pos_batches.empty
        else 0
    )
    suma_bruta_pos = (
        float(pos_batches["suma_bruta_pos"].sum())
        if not pos_batches.empty
        else 0.0
    )
    suma_neta_pos = (
        float(pos_batches["monto_abono"].sum())
        if not pos_batches.empty
        else 0.0
    )
    comision_pos_total = (
        float(pos_batches["comision_soles"].sum())
        if not pos_batches.empty
        else 0.0
    )

    print("=" * 84)
    print("COPILOTO CONTABLE PE - MODULO 2 (CONCILIADOR BANCARIO + YAPE + POS)")
    print("=" * 84)
    print(f"Base de datos SQLite      : {db_path}")
    print(f"Modelo guardado (joblib)  : {saved_model_path}")
    print(
        f"Enriquecimiento BD        : +{enrich_summary['pos_tickets_inserted']} POS "
        f"(total {enrich_summary['pos_tickets_total']:,}), "
        f"+{enrich_summary['abonos_inserted']} ABONOs "
        f"(total {enrich_summary['abonos_total']:,}), "
        f"+{enrich_summary['cargos_inserted']} CARGOs "
        f"(detracciones={enrich_summary['detracciones_total_enriched']}, "
        f"comisiones={enrich_summary['comisiones_total_enriched']})"
    )

    print("\n1) MOTOR A: CONCILIACION 1 A 1 DE PAGOS A PROVEEDORES (CARGO Q4)")
    print("-" * 84)
    print(f"  Cargos bancarios Q4     : {eval_metrics['total_cargos']:,}")
    print(
        f"  Precisión 1 a 1 (>=0.50): {eval_metrics['precision']:.2%} "
        f"({eval_metrics['true_positives']:,} / {eval_metrics['predicted_total']:,})"
    )
    print(
        f"  Recall 1 a 1 (>=0.50)   : {eval_metrics['recall']:.2%} "
        f"({eval_metrics['true_positives']:,} / {eval_metrics['true_matches_total']:,})"
    )
    print(f"  F1-Score 1 a 1          : {eval_metrics['f1']:.2%}")
    print(
        f"  CONCILIADO_AUTO (>=0.80): {eval_metrics['conciliado_auto']:,} "
        f"(Precisión: {eval_metrics['auto_precision']:.2%}, "
        f"Recall: {eval_metrics['auto_recall']:.2%})"
    )
    print(f"  REVISION (0.50 - 0.79)  : {eval_metrics['revision']:,}")
    print(f"  PENDIENTE (< 0.50)      : {eval_metrics['pendientes']:,}")
    print(
        f"  Detracciones detectadas : {eval_metrics['detracciones_detectadas']:,} / "
        f"{eval_metrics['detracciones_reales']:,} "
        f"({eval_metrics['detracciones_correctas']:,} correctas, "
        f"{eval_metrics['detracciones_auto']:,} auto)"
    )
    print(
        f"  Comisiones/ITF detect.  : {eval_metrics['comisiones_detectadas']:,} / "
        f"{eval_metrics['comisiones_reales']:,} "
        f"({eval_metrics['comisiones_correctas']:,} correctas)"
    )

    print("\n2) MOTOR B: LIQUIDACIONES AGRUPADAS YAPE / PLIN / IZIPAY / NIUBIZ (ABONO Q4)")
    print("-" * 84)
    print(
        f"  Lotes Yape/POS conciliados : {len(pos_batches):,} / {q4_abonos_total:,} abonos Q4"
    )
    print(
        f"  Tickets pos_sales concil.  : {tickets_conciliados:,} / {q4_pos_tickets_total:,} tickets Q4"
    )
    print(
        f"  Montos Q4 (Bruto / Neto)   : S/ {suma_bruta_pos:,.2f} / S/ {suma_neta_pos:,.2f} "
        f"(Comisión total: S/ {comision_pos_total:,.2f})"
    )
    if not pos_batches.empty:
        by_canal = (
            pos_batches.groupby("canal")
            .agg(
                lotes=("id_bank", "count"),
                tickets=("cantidad_tickets", "sum"),
                bruto=("suma_bruta_pos", "sum"),
                neto=("monto_abono", "sum"),
                comision_pct_prom=("comision_pct", "mean"),
            )
            .reset_index()
        )
        for row in by_canal.itertuples(index=False):
            print(
                f"    - {row.canal:<7}: {int(row.lotes):>2} lotes | "
                f"{int(row.tickets):>3} tickets | "
                f"Bruto S/ {row.bruto:>8,.2f} -> Neto S/ {row.neto:>8,.2f} "
                f"(Com. prom {row.comision_pct_prom:.2%})"
            )

    print("\n3) ACTUALIZACION SQLITE Y EXPORTACION EXCEL Q4")
    print("-" * 84)
    print(
        f"  SQLite actualizado      : {db_updates['cargos_actualizados']:,} cargos, "
        f"{db_updates['compras_actualizadas']:,} compras SIRE, "
        f"{db_updates['abonos_pos_actualizados']:,} abonos POS, "
        f"{db_updates['tickets_pos_actualizados']:,} tickets POS"
    )
    print(f"  Reporte Excel generado  : {export_summary['excel_path']}")
    print(
        f"    - CONCILIADOS_1A1     : {export_summary['rows_conciliados_1a1']:,} filas"
    )
    print(
        f"    - LOTES_YAPE_POS      : {export_summary['rows_lotes_yape_pos']:,} filas"
    )
    print(
        f"    - PENDIENTES_REVISION : {export_summary['rows_pendientes_revision']:,} filas"
    )
    print("=" * 84)


def main() -> None:
    _configure_utf8_stdout()
    parser = argparse.ArgumentParser(
        description=(
            "Ejecuta bank_enricher, entrena BankReconciler (meses 1-9), "
            "concilia meses 10-12 y exporta reporte Excel Q4."
        )
    )
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_EXPORT_PATH)
    args = parser.parse_args()

    run_pipeline(
        db_path=args.db_path,
        model_path=args.model_path,
        output_path=args.output_path,
    )


if __name__ == "__main__":
    main()

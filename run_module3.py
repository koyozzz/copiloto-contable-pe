"""CLI de producción del Módulo 3: Detector de Anomalías y Riesgo Tributario.

Flujo:
1. Carga ``sire_purchases``, ``bank_transactions`` y ``companies`` desde SQLite.
2. Entrena ``TaxRiskAuditor`` (estadísticas contextuales + RobustScaler +
   IsolationForest) usando estrictamente los meses 1-9 (2026-01 a 2026-09) y
   guarda el artefacto en ``data/models/tax_auditor.joblib``.
3. Audita todo 2026 (destacando el cierre Q4: meses 10-12), combinando Capa 1
   (SUNAT Bancarización Ley N° 28194 y Duplicados), Capa 2 (IsolationForest) y
   verificación cruzada con el Módulo 2 (``SIN_CRUCE_BANCARIO`` en Q4).
4. Persiste las alertas en ``risk_alerts`` de forma idempotente (limpiando
   alertas previas antes de reinsertar).
5. Exporta ``data/exports/reporte_preauditoria_2026Q4.xlsx`` con las hojas
   ``ALERTAS_TRIBUTARIAS_Y_ML`` y ``RESUMEN_RIESGO_EMPRESA`` e imprime el
   resumen completo en consola.
"""

from __future__ import annotations

import argparse
from pathlib import Path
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

from src.core.database import DEFAULT_DB_PATH, connection_scope
from src.ml.auditor.model import (
    ALERT_TYPE_BANCARIZACION,
    ALERT_TYPE_DUPLICADO,
    ALERT_TYPE_ML,
    ALERT_TYPE_SIN_CRUCE,
    DEFAULT_MODEL_PATH,
    TaxRiskAuditor,
)

DEFAULT_EXPORT_PATH = (
    PROJECT_ROOT / "data" / "exports" / "reporte_preauditoria_2026Q4.xlsx"
)

ALERTAS_SHEET_COLS = [
    "Alerta_ID",
    "Severidad",
    "Tipo_Alerta",
    "Score_Riesgo",
    "Trimestre",
    "Periodo",
    "Company_RUC",
    "Empresa",
    "Rubro",
    "SIRE_Purchase_ID",
    "Bank_Tx_ID",
    "Fecha_Emision",
    "Comprobante",
    "RUC_Proveedor",
    "Razon_Social_Proveedor",
    "Cuenta_PCGE",
    "Moneda",
    "Total_CP",
    "Total_PEN",
    "Ratio_vs_Cuenta",
    "Ratio_vs_Prov",
    "Estado",
    "Explicacion_Contador",
]

RESUMEN_SHEET_COLS = [
    "Company_RUC",
    "Empresa",
    "Rubro",
    "Total_Compras_2026",
    "Compras_Q4",
    "Total_Alertas_2026",
    "Alertas_Q4",
    "Severidad_ALTA",
    "Severidad_MEDIA",
    "Severidad_BAJA",
    "Bancarizacion_Ley28194",
    "Duplicados",
    "Anomalia_ML",
    "Sin_Cruce_Bancario_Q4",
    "Monto_Expuesto_PEN_2026",
    "Monto_Expuesto_PEN_Q4",
]

SEVERITY_FILLS = {
    "ALTA": PatternFill(start_color="FCE4D6", end_color="FCE4D6", fill_type="solid"),
    "MEDIA": PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid"),
    "BAJA": PatternFill(start_color="DDEBF7", end_color="DDEBF7", fill_type="solid"),
}


def _configure_utf8_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")


def _load_audit_data(
    db_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    with connection_scope(db_path) as conn:
        companies = pd.read_sql(
            "SELECT company_ruc, razon_social, rubro FROM companies ORDER BY company_ruc",
            conn,
        )
        purchases = pd.read_sql(
            "SELECT * FROM sire_purchases ORDER BY fecha_emision, id",
            conn,
        )
        bank = pd.read_sql(
            "SELECT * FROM bank_transactions ORDER BY fecha_operacion, id",
            conn,
        )
    return companies, purchases, bank


def _persist_risk_alerts_idempotent(
    db_path: Path,
    alerts_df: pd.DataFrame,
) -> list[int]:
    """Limpia ``risk_alerts`` previas e inserta las nuevas alertas sin duplicar."""
    records = [
        (
            str(r.company_ruc),
            int(r.sire_purchase_id),
            int(r.bank_transaction_id) if pd.notna(r.bank_transaction_id) else None,
            str(r.alert_type),
            str(r.severity),
            float(r.score),
            str(r.description),
            str(r.status),
        )
        for r in alerts_df.itertuples(index=False)
    ]

    with connection_scope(db_path) as conn:
        conn.execute("DELETE FROM risk_alerts")
        conn.execute("DELETE FROM sqlite_sequence WHERE name = 'risk_alerts'")
        if records:
            conn.executemany(
                """
                INSERT INTO risk_alerts (
                    company_ruc, sire_purchase_id, bank_transaction_id,
                    alert_type, severity, score, description, status
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                records,
            )
        inserted_ids = [
            int(row["id"])
            for row in conn.execute(
                "SELECT id FROM risk_alerts ORDER BY id"
            ).fetchall()
        ]
    return inserted_ids


def _style_worksheet(
    ws: Worksheet,
    columns: list[str],
    numeric_formats: dict[str, str],
    *,
    severity_col_name: str | None = None,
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

    if severity_col_name and severity_col_name in col_index_by_name:
        sev_col_idx = col_index_by_name[severity_col_name]
        for row_idx in range(2, ws.max_row + 1):
            sev_cell = ws.cell(row=row_idx, column=sev_col_idx)
            fill = SEVERITY_FILLS.get(str(sev_cell.value or "").upper())
            if fill is not None:
                sev_cell.fill = fill
                sev_cell.font = Font(name="Calibri", size=11, bold=True)

    for col_idx, col_name in enumerate(columns, start=1):
        max_len = len(col_name)
        for row_idx in range(2, ws.max_row + 1):
            val = ws.cell(row=row_idx, column=col_idx).value
            if val is not None:
                max_len = max(max_len, len(str(val)))
        ws.column_dimensions[get_column_letter(col_idx)].width = min(
            max(max_len + 3, 12), 68
        )


def _build_company_summary(
    companies_df: pd.DataFrame,
    scored_df: pd.DataFrame,
    alerts_df: pd.DataFrame,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for comp in companies_df.itertuples(index=False):
        ruc = str(comp.company_ruc)
        comp_scored = scored_df[scored_df["company_ruc"] == ruc]
        comp_alerts = alerts_df[alerts_df["company_ruc"] == ruc]

        q4_scored = comp_scored[comp_scored["fecha_emision_str"] >= "2026-10-01"]
        q4_alerts = comp_alerts[comp_alerts["es_q4"] == 1]

        # Exposición única por comprobante (evita doble conteo si tiene >=2 alertas)
        unique_flagged_all = comp_alerts.drop_duplicates(subset=["sire_purchase_id"])
        unique_flagged_q4 = q4_alerts.drop_duplicates(subset=["sire_purchase_id"])

        rows.append(
            {
                "Company_RUC": ruc,
                "Empresa": str(comp.razon_social),
                "Rubro": str(comp.rubro),
                "Total_Compras_2026": int(len(comp_scored)),
                "Compras_Q4": int(len(q4_scored)),
                "Total_Alertas_2026": int(len(comp_alerts)),
                "Alertas_Q4": int(len(q4_alerts)),
                "Severidad_ALTA": int((comp_alerts["severity"] == "ALTA").sum()),
                "Severidad_MEDIA": int((comp_alerts["severity"] == "MEDIA").sum()),
                "Severidad_BAJA": int((comp_alerts["severity"] == "BAJA").sum()),
                "Bancarizacion_Ley28194": int(
                    (comp_alerts["alert_type"] == ALERT_TYPE_BANCARIZACION).sum()
                ),
                "Duplicados": int(
                    (comp_alerts["alert_type"] == ALERT_TYPE_DUPLICADO).sum()
                ),
                "Anomalia_ML": int(
                    (comp_alerts["alert_type"] == ALERT_TYPE_ML).sum()
                ),
                "Sin_Cruce_Bancario_Q4": int(
                    (comp_alerts["alert_type"] == ALERT_TYPE_SIN_CRUCE).sum()
                ),
                "Monto_Expuesto_PEN_2026": round(
                    float(unique_flagged_all["total_pen"].sum()), 2
                ),
                "Monto_Expuesto_PEN_Q4": round(
                    float(unique_flagged_q4["total_pen"].sum()), 2
                ),
            }
        )

    return rows


def export_preaudit_excel(
    *,
    output_path: Path,
    alerts_df: pd.DataFrame,
    alert_ids: list[int],
    companies_df: pd.DataFrame,
    scored_df: pd.DataFrame,
) -> dict[str, Any]:
    """Exporta reporte Excel con hojas ``ALERTAS_TRIBUTARIAS_Y_ML`` y ``RESUMEN_RIESGO_EMPRESA``."""
    company_meta = {
        str(r.company_ruc): (str(r.razon_social), str(r.rubro))
        for r in companies_df.itertuples(index=False)
    }

    wb = Workbook()

    # ------------------------------------------------------------------
    # Hoja 1: ALERTAS_TRIBUTARIAS_Y_ML (ordenadas por severidad y score)
    # ------------------------------------------------------------------
    ws_alerts = wb.active
    ws_alerts.title = "ALERTAS_TRIBUTARIAS_Y_ML"
    ws_alerts.append(ALERTAS_SHEET_COLS)

    for idx, r in enumerate(alerts_df.itertuples(index=False)):
        alert_id = alert_ids[idx] if idx < len(alert_ids) else idx + 1
        empresa, rubro = company_meta.get(str(r.company_ruc), ("", ""))
        trimestre = "Q4_CIERRE" if int(r.es_q4) == 1 else "Q1_Q3"
        bank_id = (
            int(r.bank_transaction_id)
            if pd.notna(r.bank_transaction_id)
            else ""
        )
        ws_alerts.append(
            [
                alert_id,
                str(r.severity),
                str(r.alert_type),
                round(float(r.score), 4),
                trimestre,
                str(r.periodo),
                str(r.company_ruc),
                empresa,
                rubro,
                int(r.sire_purchase_id),
                bank_id,
                str(r.fecha_emision),
                str(r.comprobante),
                str(r.ruc_proveedor),
                str(r.razon_social_proveedor),
                str(r.cuenta_activa),
                str(r.moneda),
                round(float(r.total_cp), 2),
                round(float(r.total_pen), 2),
                round(float(r.ratio_vs_cuenta), 2),
                round(float(r.ratio_vs_prov), 2),
                str(r.status),
                str(r.description),
            ]
        )

    _style_worksheet(
        ws_alerts,
        ALERTAS_SHEET_COLS,
        {
            "Score_Riesgo": "0.0000",
            "Total_CP": "#,##0.00",
            "Total_PEN": "#,##0.00",
            "Ratio_vs_Cuenta": "0.00",
            "Ratio_vs_Prov": "0.00",
        },
        severity_col_name="Severidad",
    )

    # ------------------------------------------------------------------
    # Hoja 2: RESUMEN_RIESGO_EMPRESA
    # ------------------------------------------------------------------
    ws_res = wb.create_sheet(title="RESUMEN_RIESGO_EMPRESA")
    ws_res.append(RESUMEN_SHEET_COLS)

    summary_rows = _build_company_summary(companies_df, scored_df, alerts_df)
    for item in summary_rows:
        ws_res.append([item[col] for col in RESUMEN_SHEET_COLS])

    if summary_rows:
        totals_row = [
            "TOTAL",
            "CONSOLIDADO ESTUDIO CONTABLE",
            "MULTI_RUBRO",
            sum(r["Total_Compras_2026"] for r in summary_rows),
            sum(r["Compras_Q4"] for r in summary_rows),
            sum(r["Total_Alertas_2026"] for r in summary_rows),
            sum(r["Alertas_Q4"] for r in summary_rows),
            sum(r["Severidad_ALTA"] for r in summary_rows),
            sum(r["Severidad_MEDIA"] for r in summary_rows),
            sum(r["Severidad_BAJA"] for r in summary_rows),
            sum(r["Bancarizacion_Ley28194"] for r in summary_rows),
            sum(r["Duplicados"] for r in summary_rows),
            sum(r["Anomalia_ML"] for r in summary_rows),
            sum(r["Sin_Cruce_Bancario_Q4"] for r in summary_rows),
            round(sum(r["Monto_Expuesto_PEN_2026"] for r in summary_rows), 2),
            round(sum(r["Monto_Expuesto_PEN_Q4"] for r in summary_rows), 2),
        ]
        ws_res.append(totals_row)
        total_row_idx = ws_res.max_row
        for col_idx in range(1, len(RESUMEN_SHEET_COLS) + 1):
            ws_res.cell(row=total_row_idx, column=col_idx).font = Font(
                name="Calibri", size=11, bold=True
            )

    _style_worksheet(
        ws_res,
        RESUMEN_SHEET_COLS,
        {
            "Total_Compras_2026": "#,##0",
            "Compras_Q4": "#,##0",
            "Total_Alertas_2026": "#,##0",
            "Alertas_Q4": "#,##0",
            "Severidad_ALTA": "#,##0",
            "Severidad_MEDIA": "#,##0",
            "Severidad_BAJA": "#,##0",
            "Bancarizacion_Ley28194": "#,##0",
            "Duplicados": "#,##0",
            "Anomalia_ML": "#,##0",
            "Sin_Cruce_Bancario_Q4": "#,##0",
            "Monto_Expuesto_PEN_2026": "#,##0.00",
            "Monto_Expuesto_PEN_Q4": "#,##0.00",
        },
    )

    resolved_out = Path(output_path)
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(resolved_out)

    return {
        "excel_path": resolved_out,
        "rows_alertas": len(alerts_df),
        "rows_resumen": len(summary_rows),
        "summary_rows": summary_rows,
    }


def run_pipeline(
    *,
    db_path: Path,
    model_path: Path,
    output_path: Path,
) -> None:
    companies_df, purchases_df, bank_df = _load_audit_data(db_path)
    if purchases_df.empty:
        raise RuntimeError(
            f"La tabla sire_purchases en {db_path} está vacía. Ejecuta primero run_seed.py."
        )

    mes = pd.to_datetime(purchases_df["fecha_emision"]).dt.month
    train_df = purchases_df[mes <= 9].copy()
    if train_df.empty:
        raise RuntimeError(
            "Se requieren compras en los meses 1-9 para entrenar TaxRiskAuditor."
        )

    # 1. Entrenar con meses 1-9 y guardar en joblib
    auditor = TaxRiskAuditor()
    auditor.train(train_df)
    saved_model_path = auditor.save(model_path)

    # 2. Cargar artefacto persistido y auditar todo 2026 (destacando cierre Q4)
    loaded_auditor = TaxRiskAuditor.load(saved_model_path)
    scored_df, alerts_df = loaded_auditor.generate_alerts(
        purchases_df, bank_df=bank_df
    )
    metrics = loaded_auditor.evaluate_detection(scored_df)

    # 3. Persistir en risk_alerts de forma idempotente
    alert_ids = _persist_risk_alerts_idempotent(db_path, alerts_df)

    # 4. Exportar Excel de pre-auditoría Q4
    export_summary = export_preaudit_excel(
        output_path=output_path,
        alerts_df=alerts_df,
        alert_ids=alert_ids,
        companies_df=companies_df,
        scored_df=scored_df,
    )

    # 5. Imprimir resumen completo en consola
    q4_alerts = alerts_df[alerts_df["es_q4"] == 1] if not alerts_df.empty else alerts_df
    q4_count = int((mes >= 10).sum())

    print("=" * 84)
    print("COPILOTO CONTABLE PE - MODULO 3 (DETECTOR DE ANOMALIAS Y RIESGO TRIBUTARIO)")
    print("=" * 84)
    print(f"Base de datos SQLite      : {db_path}")
    print(f"Modelo guardado (joblib)  : {saved_model_path}")
    print(
        f"Compras entrenamiento     : {len(train_df):,} (meses 1-9) | "
        f"Auditadas 2026: {len(purchases_df):,} (Q4: {q4_count:,})"
    )
    print(
        f"Alertas persistidas SQLite: {len(alert_ids):,} en risk_alerts "
        f"(Q4: {len(q4_alerts):,})"
    )

    print("\n1) RESUMEN DE ALERTAS POR TIPO (2026 TOTAL vs CIERRE Q4)")
    print("-" * 84)
    for alert_type in (
        ALERT_TYPE_BANCARIZACION,
        ALERT_TYPE_DUPLICADO,
        ALERT_TYPE_ML,
        ALERT_TYPE_SIN_CRUCE,
    ):
        cnt_all = int((alerts_df["alert_type"] == alert_type).sum()) if not alerts_df.empty else 0
        cnt_q4 = int((q4_alerts["alert_type"] == alert_type).sum()) if not q4_alerts.empty else 0
        print(f"  {alert_type:<26}: {cnt_all:>4} alertas 2026  |  {cnt_q4:>3} en Q4")

    print("\n2) RESUMEN DE ALERTAS POR SEVERIDAD (2026 TOTAL vs CIERRE Q4)")
    print("-" * 84)
    for sev in ("ALTA", "MEDIA", "BAJA"):
        cnt_all = int((alerts_df["severity"] == sev).sum()) if not alerts_df.empty else 0
        cnt_q4 = int((q4_alerts["severity"] == sev).sum()) if not q4_alerts.empty else 0
        print(f"  {sev:<10}: {cnt_all:>4} alertas 2026  |  {cnt_q4:>3} en Q4")

    print("\n3) METRICAS DE DETECCION (CAPA 1 SUNAT + CAPA 2 ISOLATION FOREST)")
    print("-" * 84)
    for label, key in (
        ("Solo Reglas SUNAT (2026)", "all_reglas"),
        ("Solo IsolationForest (2026)", "all_ml"),
        ("Sistema Híbrido (Todo 2026)", "all_hibrido"),
        ("Sistema Híbrido (Cierre Q4)", "q4_hibrido"),
    ):
        m = metrics.get(key)
        if not m:
            continue
        print(
            f"  {label:<28}: P={m['precision']:.2%} | R={m['recall']:.2%} | "
            f"F1={m['f1']:.2%} ({m['predicted_anomalies']}/{m['real_anomalies']} anomalías)"
        )

    if metrics.get("breakdown_by_anomaly_type"):
        print("\n  Cobertura por tipo real de anomalía (2026):")
        for row in metrics["breakdown_by_anomaly_type"]:
            print(
                f"    - {row['anomaly_type']:<18}: {int(row['detectadas']):>2}/{int(row['total']):>2} "
                f"({row['tasa_deteccion']:.1%}) | banc={int(row['por_bancarizacion'])}, "
                f"dup={int(row['por_duplicado'])}, ml={int(row['por_ml_monto'])}"
            )

    print("\n4) RIESGO Y EXPOSICION POR EMPRESA + EXPORTACION EXCEL Q4")
    print("-" * 84)
    for comp in export_summary["summary_rows"]:
        print(
            f"  {comp['Company_RUC']} ({comp['Rubro']:<19}): "
            f"{comp['Total_Alertas_2026']:>2} alertas (Q4={comp['Alertas_Q4']:>2}) | "
            f"Expuesto 2026: S/ {comp['Monto_Expuesto_PEN_2026']:>10,.2f} | "
            f"Expuesto Q4: S/ {comp['Monto_Expuesto_PEN_Q4']:>9,.2f}"
        )

    print(f"\n  Reporte Excel generado    : {export_summary['excel_path']}")
    print(f"    - ALERTAS_TRIBUTARIAS_Y_ML: {export_summary['rows_alertas']:,} filas")
    print(
        f"    - RESUMEN_RIESGO_EMPRESA  : {export_summary['rows_resumen']:,} empresas (+ TOTAL)"
    )
    print("=" * 84)


def main() -> None:
    _configure_utf8_stdout()
    parser = argparse.ArgumentParser(
        description=(
            "Entrena TaxRiskAuditor (meses 1-9), audita 2026 + cruce Q4 en SQLite "
            "y exporta reporte Excel de pre-auditoría."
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

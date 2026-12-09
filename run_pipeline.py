"""Orquestador de punta a punta para cierre mensual con archivos reales de Perú.

Flujo completo:
1. Ingesta real (``tests/sample_real_files/``):
   - Propuesta RCE del SIRE (.txt separado por '|', 5 compras).
   - Comprobantes XML UBL 2.1 SUNAT (enriquecimiento de ``glosa_items`` con ``lxml``).
   - Extracto bancario CSV Interbank (normalizado con ``bank_parser.py``).
2. Módulo 1: Clasificación contable PCGE (``PCGEClassifier``) y exportación
   de asientos cuadrados a Excel CONCAR.
3. Módulo 2: Conciliación bancaria (``BankReconciler``: Motor A 1-a-1 y Motor B
   Yape/POS) con actualización en SQLite.
4. Módulo 3: Pre-auditoría SUNAT + ML + cruce Módulo 2 (``TaxRiskAuditor``),
   persistencia idempotente en ``risk_alerts`` y exportación Excel Q4.
5. Impresión del reporte consolidado del cierre mensual.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from run_module3 import (
    DEFAULT_EXPORT_PATH as DEFAULT_AUDIT_EXPORT_PATH,
    _persist_risk_alerts_idempotent,
    export_preaudit_excel,
)
from src.core.database import (
    DEFAULT_DB_PATH,
    connection_scope,
    ensure_pos_sales_table,
    ensure_sire_prediction_columns,
    init_db,
)
from src.export.concar_export import DEFAULT_EXPORTS_DIR, export_concar_compras
from src.ingestion.bank_parser import insert_bank_transactions, parse_bank_statement
from src.ingestion.sire_parser import (
    enrich_sire_with_xmls,
    parse_sire_rce,
    upsert_sire_purchases,
)
from src.ml.auditor.model import (
    DEFAULT_MODEL_PATH as DEFAULT_AUDITOR_PATH,
    TaxRiskAuditor,
)
from src.ml.classifier.model import (
    DEFAULT_MODEL_PATH as DEFAULT_CLASSIFIER_PATH,
    PCGEClassifier,
)
from src.ml.reconciler.model import (
    DEFAULT_MODEL_PATH as DEFAULT_RECONCILER_PATH,
    BankReconciler,
)
from tests.sample_real_files.generate_samples import (
    BANK_CSV_FILENAME,
    SAMPLE_DIR,
    SIRE_TXT_FILENAME,
    generate_sample_real_files,
)


def _configure_utf8_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")


def _ensure_sample_files(sample_dir: Path) -> tuple[Path, list[Path], Path]:
    sire_path = sample_dir / SIRE_TXT_FILENAME
    bank_path = sample_dir / BANK_CSV_FILENAME
    xml_paths = sorted(sample_dir.glob("*.xml"))
    if not sire_path.exists() or not bank_path.exists() or len(xml_paths) < 2:
        generate_sample_real_files(sample_dir)
        xml_paths = sorted(sample_dir.glob("*.xml"))
    return sire_path, xml_paths, bank_path


def run_end_to_end(
    *,
    db_path: Path,
    sample_dir: Path,
    threshold: float,
) -> None:
    if not db_path.exists():
        init_db(db_path, reset=False)
    else:
        with connection_scope(db_path) as conn:
            ensure_sire_prediction_columns(conn)
            ensure_pos_sales_table(conn)

    sire_path, xml_paths, bank_path = _ensure_sample_files(sample_dir)

    # ------------------------------------------------------------------
    # PASO 1: Ingesta real SIRE + XML UBL 2.1 + Extracto Bancario
    # ------------------------------------------------------------------
    sire_df = parse_sire_rce(sire_path)
    sire_enriched_df, xml_stats = enrich_sire_with_xmls(sire_df, xml_paths)
    bank_parsed_df = parse_bank_statement(bank_path)

    with connection_scope(db_path) as conn:
        ingested_sire_df = upsert_sire_purchases(conn, sire_enriched_df)
        ingested_bank_df, bank_new_cnt = insert_bank_transactions(conn, bank_parsed_df)

        # Restablece conciliación del lote de muestra para que re-ejecutar sea idempotente
        sire_ids = [int(x) for x in ingested_sire_df["id"]]
        bank_ids = [int(x) for x in ingested_bank_df["id"]]
        if sire_ids:
            ph_s = ",".join("?" for _ in sire_ids)
            conn.execute(
                f"UPDATE sire_purchases SET estado_conciliacion = 'PENDIENTE' WHERE id IN ({ph_s})",
                sire_ids,
            )
        if bank_ids:
            ph_b = ",".join("?" for _ in bank_ids)
            conn.execute(
                f"UPDATE bank_transactions SET sire_purchase_id = NULL, estado_conciliacion = 'PENDIENTE' WHERE id IN ({ph_b})",
                bank_ids,
            )

    target_ruc = str(ingested_sire_df["company_ruc"].iloc[0])
    target_periodo = str(ingested_sire_df["periodo"].iloc[0])

    # ------------------------------------------------------------------
    # PASO 2: Módulo 1 - Clasificador PCGE + Excel CONCAR
    # ------------------------------------------------------------------
    classifier = PCGEClassifier.load(DEFAULT_CLASSIFIER_PATH)
    preds = classifier.predict_with_confidence(ingested_sire_df, threshold=threshold)

    with connection_scope(db_path) as conn:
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
            [
                (
                    str(r.cuenta_gasto_pred),
                    str(r.cuenta_gasto_pred),
                    str(r.cuenta_destino_pred),
                    float(r.confianza),
                    float(r.confianza),
                    str(r.estado_revision),
                    int(pid),
                )
                for pid, r in zip(ingested_sire_df["id"], preds.itertuples(index=False))
            ],
        )

    concar_path = (
        DEFAULT_EXPORTS_DIR / f"concar_compras_{target_ruc}_{target_periodo}.xlsx"
    )
    concar_summary = export_concar_compras(
        company_ruc=target_ruc,
        periodo=target_periodo,
        db_path=db_path,
        output_path=concar_path,
    )

    # ------------------------------------------------------------------
    # PASO 3: Módulo 2 - Conciliación Bancaria (Motor A + Motor B)
    # ------------------------------------------------------------------
    reconciler = BankReconciler.load(DEFAULT_RECONCILER_PATH)
    with connection_scope(db_path) as conn:
        pending_sire = pd.read_sql(
            """
            SELECT *
            FROM sire_purchases
            WHERE company_ruc = ?
              AND estado_conciliacion IN ('PENDIENTE', 'REVISION')
            """,
            conn,
            params=(target_ruc,),
        )
        ingested_bank_fresh = pd.read_sql(
            f"SELECT * FROM bank_transactions WHERE id IN ({','.join('?' for _ in bank_ids)})",
            conn,
            params=bank_ids,
        )
        pending_pos = pd.read_sql(
            """
            SELECT *
            FROM pos_sales
            WHERE company_ruc = ?
              AND estado_conciliacion = 'PENDIENTE'
            """,
            conn,
            params=(target_ruc,),
        )

        recon = reconciler.reconcile(
            pending_sire, ingested_bank_fresh, pending_pos
        )
        cargos_matches = recon["cargos"]
        pos_batches = recon["pos_batches"]

        if not cargos_matches.empty:
            conn.executemany(
                """
                UPDATE bank_transactions
                SET sire_purchase_id = ?,
                    estado_conciliacion = ?
                WHERE id = ?
                """,
                [
                    (int(r.id_comp), str(r.estado_conciliacion), int(r.id_bank))
                    for r in cargos_matches.itertuples(index=False)
                ],
            )
            conn.executemany(
                """
                UPDATE sire_purchases
                SET estado_conciliacion = ?
                WHERE id = ?
                """,
                [
                    (str(r.estado_conciliacion), int(r.id_comp))
                    for r in cargos_matches.itertuples(index=False)
                ],
            )

        if not pos_batches.empty:
            conn.executemany(
                "UPDATE bank_transactions SET estado_conciliacion = 'CONCILIADO_POS' WHERE id = ?",
                [(int(r.id_bank),) for r in pos_batches.itertuples(index=False)],
            )
            ticket_updates = [
                (int(r.id_bank), int(tid))
                for r in pos_batches.itertuples(index=False)
                for tid in r.ticket_ids
            ]
            if ticket_updates:
                conn.executemany(
                    "UPDATE pos_sales SET estado_conciliacion = 'CONCILIADO_POS', bank_transaction_id = ? WHERE id = ?",
                    ticket_updates,
                )

    # ------------------------------------------------------------------
    # PASO 4: Módulo 3 - Pre-auditoría SUNAT + ML + Cruce M2
    # ------------------------------------------------------------------
    auditor = TaxRiskAuditor.load(DEFAULT_AUDITOR_PATH)
    with connection_scope(db_path) as conn:
        companies_df = pd.read_sql(
            "SELECT company_ruc, razon_social, rubro FROM companies ORDER BY company_ruc",
            conn,
        )
        all_purchases_df = pd.read_sql(
            "SELECT * FROM sire_purchases ORDER BY fecha_emision, id",
            conn,
        )
        all_bank_df = pd.read_sql(
            "SELECT * FROM bank_transactions ORDER BY fecha_operacion, id",
            conn,
        )

    scored_df, all_alerts_df = auditor.generate_alerts(
        all_purchases_df, bank_df=all_bank_df
    )
    alert_ids = _persist_risk_alerts_idempotent(db_path, all_alerts_df)
    audit_export_summary = export_preaudit_excel(
        output_path=DEFAULT_AUDIT_EXPORT_PATH,
        alerts_df=all_alerts_df,
        alert_ids=alert_ids,
        companies_df=companies_df,
        scored_df=scored_df,
    )

    sample_alerts_df = all_alerts_df[
        all_alerts_df["sire_purchase_id"].isin(sire_ids)
    ].copy()

    # Métricas consolidadas del cierre mensual para (target_ruc, target_periodo)
    with connection_scope(db_path) as conn:
        cierre_stats = conn.execute(
            """
            SELECT
                COUNT(*) AS total_compras,
                SUM(CASE WHEN LOWER(COALESCE(estado_revision, '')) IN ('auto', 'validado') THEN 1 ELSE 0 END) AS auto_clasif,
                SUM(CASE WHEN LOWER(COALESCE(estado_revision, '')) = 'revisar' THEN 1 ELSE 0 END) AS rev_clasif,
                SUM(CASE WHEN estado_conciliacion IN ('CONCILIADO_AUTO', 'CONCILIADO_POS') THEN 1 ELSE 0 END) AS compras_conc,
                ROUND(SUM(CASE WHEN moneda = 'PEN' THEN total_cp ELSE total_cp * tipo_cambio END), 2) AS monto_pen
            FROM sire_purchases
            WHERE company_ruc = ? AND periodo = ?
            """,
            (target_ruc, target_periodo),
        ).fetchone()
        cierre_alertas_cnt = conn.execute(
            """
            SELECT COUNT(*)
            FROM risk_alerts ra
            JOIN sire_purchases sp ON sp.id = ra.sire_purchase_id
            WHERE ra.company_ruc = ? AND sp.periodo = ?
            """,
            (target_ruc, target_periodo),
        ).fetchone()[0]

    # ------------------------------------------------------------------
    # PASO 5: Reporte consolidado del cierre mensual en consola
    # ------------------------------------------------------------------
    print("=" * 88)
    print("COPILOTO CONTABLE PE - PIPELINE END-TO-END (CIERRE MENSUAL)")
    print("=" * 88)
    print(f"Empresa / Periodo        : {target_ruc} | {target_periodo}")
    print(f"Base de datos SQLite     : {db_path}")
    print(
        f"Archivos de entrada      : {sire_path.name} ({len(sire_df)} compras), "
        f"{xml_stats['xml_matched']}/{xml_stats['xml_parsed']} XML UBL 2.1, "
        f"{bank_path.name} ({len(bank_parsed_df)} movs, +{bank_new_cnt} nuevos)"
    )

    print("\n1) MODULO 1: CLASIFICACION PCGE DE COMPRAS INGESTADAS + CONCAR")
    print("-" * 88)
    for row_in, row_pred in zip(
        ingested_sire_df.itertuples(index=False), preds.itertuples(index=False)
    ):
        cp_code = f"{row_in.serie}-{row_in.numero}"
        print(
            f"  ID={int(row_in.id):<4} | {cp_code:<13} | {str(row_in.razon_social_proveedor)[:28]:<28} | "
            f"S/ {float(row_in.total_cp):>9,.2f} | Cta {row_pred.cuenta_gasto_pred} "
            f"(Dest {row_pred.cuenta_destino_pred}) | Conf {row_pred.confianza:.1%} [{row_pred.estado_revision}]"
        )
    print(
        f"  CONCAR ({target_periodo})          : {concar_summary['asientos_cuadrados']}/"
        f"{concar_summary['asientos_generados']} asientos cuadrados | "
        f"Debe/Haber PEN: {concar_summary['total_debe_pen']:,.2f} | "
        f"Archivo: {concar_summary['excel_path']}"
    )

    print("\n2) MODULO 2: CONCILIACION BANCARIA DEL EXTRACTO INGESTADO")
    print("-" * 88)
    for r in cargos_matches.itertuples(index=False):
        print(
            f"  Banco {r.numero_operacion:<10} (S/ {float(r.monto):>9,.2f}) <-> "
            f"{r.cp_key:<13} (S/ {float(r.total_cp):>9,.2f}) | "
            f"{r.tipo_cruce:<12} | Prob {float(r.probabilidad):.1%} [{r.estado_conciliacion}]"
        )
    if len(cargos_matches) < len(ingested_sire_df):
        matched_comp_ids = set(int(x) for x in cargos_matches["id_comp"]) if not cargos_matches.empty else set()
        for row_in in ingested_sire_df.itertuples(index=False):
            if int(row_in.id) not in matched_comp_ids:
                print(
                    f"  SIN PAGO EN EXTRACTO    : {row_in.serie}-{row_in.numero} "
                    f"({row_in.razon_social_proveedor}, S/ {float(row_in.total_cp):,.2f}) -> PENDIENTE"
                )

    print("\n3) MODULO 3: PRE-AUDITORIA TRIBUTARIA Y ML (LOTE + CIERRE)")
    print("-" * 88)
    if sample_alerts_df.empty:
        print("  Sin alertas en el lote real ingestada.")
    else:
        for r in sample_alerts_df.itertuples(index=False):
            print(
                f"  [{r.severity:<5}] {r.alert_type:<24} | {r.comprobante:<13} | "
                f"{r.description}"
            )
    print(
        f"  Pre-auditoría SQLite/XLS: {len(alert_ids)} alertas totales 2026 | "
        f"Excel: {audit_export_summary['excel_path']}"
    )

    print("\n4) RESUMEN CONSOLIDADO DEL CIERRE MENSUAL (20603378459 - 202612)")
    print("-" * 88)
    total_c = int(cierre_stats["total_compras"])
    auto_c = int(cierre_stats["auto_clasif"])
    rev_c = int(cierre_stats["rev_clasif"])
    conc_c = int(cierre_stats["compras_conc"])
    print(f"  Total compras periodo   : {total_c:,} (Monto PEN: S/ {float(cierre_stats['monto_pen']):,.2f})")
    print(f"  Auto-clasificadas PCGE  : {auto_c:,} ({auto_c / total_c:.1%}) | Revisión manual: {rev_c:,}")
    print(f"  Compras conciliadas     : {conc_c:,} ({conc_c / total_c:.1%})")
    print(f"  Alertas riesgo periodo  : {cierre_alertas_cnt:,}")
    print("=" * 88)


def main() -> None:
    _configure_utf8_stdout()
    parser = argparse.ArgumentParser(
        description="Orquestador end-to-end: Ingesta real -> Módulo 1 -> Módulo 2 -> Módulo 3."
    )
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--sample-dir", type=Path, default=SAMPLE_DIR)
    parser.add_argument("--threshold", type=float, default=0.85)
    args = parser.parse_args()

    run_end_to_end(
        db_path=args.db_path,
        sample_dir=args.sample_dir,
        threshold=args.threshold,
    )


if __name__ == "__main__":
    main()

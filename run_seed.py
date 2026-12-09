"""Script raíz para inicializar la BD SQLite, poblar datos sintéticos 2026
y mostrar el conteo de compras por empresa y por cuenta PCGE.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.database import (
    DEFAULT_DB_PATH,
    connection_scope,
    fetch_company_purchase_counts,
    fetch_pcge_counts,
)
from src.core.synthetic_gen import (
    DEFAULT_SYNTHETIC_CSV_PATH,
    PCGE_ACCOUNT_NAMES,
    seed_synthetic_data,
)


def _configure_utf8_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")


def print_seed_report(db_path: Path, csv_path: Path) -> None:
    """Consulta la BD recién poblada e imprime conteos por empresa y cuenta PCGE."""
    with connection_scope(db_path) as conn:
        company_rows = fetch_company_purchase_counts(conn)
        pcge_rows = fetch_pcge_counts(conn)
        global_pcge = conn.execute(
            """
            SELECT
                cuenta_gasto_final,
                COUNT(*) AS cantidad,
                ROUND(SUM(total_cp), 2) AS monto_total
            FROM sire_purchases
            GROUP BY cuenta_gasto_final
            ORDER BY cantidad DESC, cuenta_gasto_final
            """
        ).fetchall()
        anomaly_rows = conn.execute(
            """
            SELECT
                COALESCE(anomaly_type, 'NORMAL') AS tipo,
                COUNT(*) AS cantidad
            FROM sire_purchases
            GROUP BY COALESCE(anomaly_type, 'NORMAL')
            ORDER BY cantidad DESC
            """
        ).fetchall()
        bank_count = conn.execute(
            "SELECT COUNT(*) AS total FROM bank_transactions"
        ).fetchone()["total"]
        cross_rubro_rows = conn.execute(
            """
            SELECT
                sp.razon_social_proveedor,
                c.rubro,
                sp.cuenta_gasto_final,
                COUNT(*) AS cantidad
            FROM sire_purchases sp
            JOIN companies c ON c.company_ruc = sp.company_ruc
            WHERE sp.razon_social_proveedor IN (
                'SODIMAC PERU S.A.',
                'FERRETERIA DISTRIBUIDORA CENTRAL LIMA S.A.C.',
                'MAKRO SUPERMAYORISTA S.A.'
            )
            GROUP BY sp.razon_social_proveedor, c.rubro, sp.cuenta_gasto_final
            ORDER BY sp.razon_social_proveedor, c.rubro, cantidad DESC
            """
        ).fetchall()

    print("=" * 84)
    print("COPILOTO CONTABLE PE - SEED INICIAL COMPLETADO")
    print("=" * 84)
    print(f"Base de datos SQLite : {db_path}")
    print(f"CSV sintético        : {csv_path}")
    print(f"Movimientos bancarios: {bank_count:,}")

    print("\n1) CONTEO POR EMPRESA")
    print("-" * 84)
    print(f"{'RUC':<13} {'RUBRO':<21} {'COMPRAS':>8} {'ANOM.':>7} {'MONTO TOTAL (S/)':>18}  RAZON SOCIAL")
    print("-" * 84)
    total_compras = 0
    total_anom = 0
    for row in company_rows:
        total_compras += row["total_compras"]
        total_anom += row["total_anomalias"]
        print(
            f"{row['company_ruc']:<13} "
            f"{row['rubro']:<21} "
            f"{row['total_compras']:>8,} "
            f"{row['total_anomalias']:>7,} "
            f"{row['monto_total']:>18,.2f}  "
            f"{row['razon_social']}"
        )
    print("-" * 84)
    print(f"{'TOTAL':<35} {total_compras:>8,} {total_anom:>7,} ({(total_anom / total_compras * 100):.2f}%)")

    print("\n2) CONTEO GLOBAL POR CUENTA PCGE")
    print("-" * 84)
    print(f"{'CUENTA':<8} {'DESCRIPCION PCGE':<48} {'COMPRAS':>10} {'MONTO TOTAL':>14}")
    print("-" * 84)
    for row in global_pcge:
        cuenta = row["cuenta_gasto_final"]
        desc = PCGE_ACCOUNT_NAMES.get(cuenta, "Cuenta PCGE")
        print(
            f"{cuenta:<8} {desc:<48} {row['cantidad']:>10,} {row['monto_total']:>14,.2f}"
        )

    print("\n3) CONTEO POR EMPRESA Y CUENTA PCGE")
    print("-" * 84)
    current_ruc = None
    for row in pcge_rows:
        if row["company_ruc"] != current_ruc:
            current_ruc = row["company_ruc"]
            print(f"\n[{row['company_ruc']} - {row['rubro']}]")
        cuenta = row["cuenta_gasto_final"]
        desc = PCGE_ACCOUNT_NAMES.get(cuenta, "Cuenta PCGE")
        print(f"  {cuenta:<6} {desc:<48} -> {row['cantidad']:>5,} compras (Total: {row['monto_total']:>11,.2f})")

    print("\n4) DISTRIBUCION DE ANOMALIAS")
    print("-" * 84)
    for row in anomaly_rows:
        pct = (row["cantidad"] / total_compras) * 100 if total_compras else 0.0
        print(f"  {row['tipo']:<20}: {row['cantidad']:>5,} ({pct:.2f}%)")

    print("\n5) EJEMPLO DE PROVEEDORES COMPARTIDOS CON MAPEO PCGE SEGUN RUBRO")
    print("-" * 84)
    for row in cross_rubro_rows:
        cuenta = row["cuenta_gasto_final"]
        desc = PCGE_ACCOUNT_NAMES.get(cuenta, "")
        print(
            f"  {row['razon_social_proveedor']:<44} | {row['rubro']:<20} | "
            f"{cuenta} ({desc}) x {row['cantidad']}"
        )
    print("=" * 84)


def main() -> None:
    _configure_utf8_stdout()
    parser = argparse.ArgumentParser(
        description="Crea la BD SQLite, genera 3,000 compras sintéticas de 2026 e imprime conteos."
    )
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--csv-path", type=Path, default=DEFAULT_SYNTHETIC_CSV_PATH)
    parser.add_argument("--total-purchases", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    result = seed_synthetic_data(
        db_path=args.db_path,
        csv_path=args.csv_path,
        total_purchases=args.total_purchases,
        seed=args.seed,
        reset=True,
    )
    print_seed_report(result["db_path"], result["csv_path"])


if __name__ == "__main__":
    main()

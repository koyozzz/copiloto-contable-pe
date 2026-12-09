"""Enriquecimiento idempotente de data/copiloto.db para el Módulo 2.

Agrega escenarios bancarios peruanos realistas sin duplicar datos si se ejecuta
múltiples veces:
1. Tabla ``pos_sales`` y ~350 tickets de venta diaria POS/Yape en 2026 para
   el Restaurante y la Ferretería, junto con sus abonos bancarios agrupados
   en lotes de 3 a 8 tickets (desfase 1-2 días, comisión ~2.8% Izipay/Niubiz,
   0% Yape/Plin).
2. ~80 cargos bancarios adicionales contra compras existentes sin conciliar:
   pagos netos tras detracción (88% o 90% del total_cp) y diferencias menores
   por comisión bancaria/ITF (S/ 0.50 a S/ 12.00).
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path
import random
import sqlite3
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.database import (
    DEFAULT_DB_PATH,
    connection_scope,
    ensure_pos_sales_table,
)

POS_CANALES = ("YAPE", "PLIN", "IZIPAY", "NIUBIZ")
POS_TARGET_RUBROS = ("RESTAURANTE", "COMERCIO_FERRETERIA")

DETRACCION_12_PREFIXES = ("632", "634", "637", "639")


def _configure_utf8_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")


def _fetch_target_companies(conn: sqlite3.Connection) -> list[dict[str, str]]:
    """Obtiene Restaurante y Ferretería junto con su banco y cuenta principal."""
    rows = conn.execute(
        """
        SELECT
            c.company_ruc,
            c.razon_social,
            c.rubro,
            COALESCE(
                (SELECT bt.banco FROM bank_transactions bt
                 WHERE bt.company_ruc = c.company_ruc LIMIT 1),
                CASE c.rubro
                    WHEN 'RESTAURANTE' THEN 'INTERBANK'
                    ELSE 'BCP'
                END
            ) AS banco,
            COALESCE(
                (SELECT bt.numero_cuenta FROM bank_transactions bt
                 WHERE bt.company_ruc = c.company_ruc LIMIT 1),
                CASE c.rubro
                    WHEN 'RESTAURANTE' THEN '200-3004125890'
                    ELSE '191-2458910-0-45'
                END
            ) AS numero_cuenta
        FROM companies c
        WHERE c.rubro IN ('RESTAURANTE', 'COMERCIO_FERRETERIA')
        ORDER BY c.company_ruc
        """
    ).fetchall()
    return [dict(row) for row in rows]


def _pick_batch_dates(
    rng: random.Random,
    start_date: date,
    end_date: date,
    count: int,
) -> list[date]:
    """Genera fechas ordenadas dentro de un rango, permitiendo días cercanos para lotes."""
    span = (end_date - start_date).days
    dates = [start_date + timedelta(days=rng.randint(0, span)) for _ in range(count)]
    dates.sort()
    return dates


def _build_pos_sales_and_abonos(
    companies: list[dict[str, str]],
    *,
    target_tickets: int = 350,
    seed: int = 2026,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Genera ~350 tickets POS/Yape y sus movimientos ABONO agrupados (3-8 tickets/lote)."""
    if not companies:
        return [], []

    rng = random.Random(seed)
    pos_rows: list[dict[str, Any]] = []
    abono_rows: list[dict[str, Any]] = []

    ticket_counters: dict[str, int] = {c["company_ruc"]: 1 for c in companies}
    abono_counter = 1

    # Distribuimos ~75% de los lotes en meses 1-9 (para histórico) y ~25% en Q4 (meses 10-12)
    # Con promedio ~5.3 tickets/lote, ~66 lotes producen ~350 tickets.
    q1_q3_start, q1_q3_end = date(2026, 1, 2), date(2026, 9, 27)
    q4_start, q4_end = date(2026, 10, 1), date(2026, 12, 28)

    # Planificamos lotes garantizando representación de ambas empresas y los 4 canales en Q1-Q3 y Q4
    planned_batches: list[tuple[dict[str, str], str, date, int]] = []
    total_planned_tickets = 0

    # 1) Bloque Q4 primero (~25% de tickets en meses 10-12 garantizando los 4 canales)
    q4_slots: list[tuple[dict[str, str], str]] = [
        (comp, canal) for comp in companies for canal in POS_CANALES
    ]
    q4_target_tickets = max(3, round(target_tickets * 0.25))
    q4_pairs_all = q4_slots * 2
    q4_selected: list[tuple[dict[str, str], str, int]] = []
    for comp, canal in q4_pairs_all:
        if total_planned_tickets >= q4_target_tickets and len(q4_selected) >= min(
            len(q4_slots), max(1, q4_target_tickets // 4)
        ):
            break
        remaining_q4 = q4_target_tickets - total_planned_tickets
        size = rng.randint(3, 8) if remaining_q4 > 8 else max(3, remaining_q4)
        q4_selected.append((comp, canal, size))
        total_planned_tickets += size

    q4_dates = _pick_batch_dates(rng, q4_start, q4_end, len(q4_selected))
    for (comp, canal, size), b_date in zip(q4_selected, q4_dates):
        planned_batches.append((comp, canal, b_date, size))

    # 2) Bloque Q1-Q3 hasta alcanzar ~target_tickets
    q1_q3_batches_meta: list[tuple[dict[str, str], str, int]] = []
    while total_planned_tickets < target_tickets:
        comp = rng.choice(companies)
        if comp["rubro"] == "RESTAURANTE":
            canal = rng.choices(POS_CANALES, weights=(35, 20, 25, 20), k=1)[0]
        else:
            canal = rng.choices(POS_CANALES, weights=(30, 20, 25, 25), k=1)[0]
        remaining = target_tickets - total_planned_tickets
        if remaining <= 8:
            size = max(3, remaining)
        else:
            size = rng.randint(3, 8)
        q1_q3_batches_meta.append((comp, canal, size))
        total_planned_tickets += size

    q1_q3_dates = _pick_batch_dates(
        rng, q1_q3_start, q1_q3_end, len(q1_q3_batches_meta)
    )
    for (comp, canal, size), b_date in zip(q1_q3_batches_meta, q1_q3_dates):
        planned_batches.append((comp, canal, b_date, size))

    planned_batches.sort(key=lambda item: (item[2], item[0]["company_ruc"], item[1]))

    for batch_idx, (comp, canal, batch_date, batch_size) in enumerate(
        planned_batches, start=1
    ):
        ruc = comp["company_ruc"]
        serie = "B001" if comp["rubro"] == "RESTAURANTE" else "B002"
        batch_sum = 0.0

        for _ in range(batch_size):
            # Todos los tickets del lote tienen fecha en batch_date o 1 día antes
            # para quedar dentro de la ventana de 1 a 2 días respecto al abono.
            ticket_lag = rng.choice((0, 0, 0, 1))
            venta_date = batch_date - timedelta(days=ticket_lag)
            if batch_date >= q4_start and venta_date < q4_start:
                venta_date = q4_start
            if venta_date.year < 2026:
                venta_date = date(2026, 1, 1)

            if comp["rubro"] == "RESTAURANTE":
                monto_bruto = round(rng.uniform(24.0, 210.0), 2)
            else:
                monto_bruto = round(rng.uniform(35.0, 340.0), 2)

            num = ticket_counters[ruc]
            ticket_counters[ruc] += 1
            comprobante_ref = f"{serie}-{num:06d}"

            pos_rows.append(
                {
                    "company_ruc": ruc,
                    "fecha_venta": venta_date.isoformat(),
                    "canal": canal,
                    "comprobante_ref": comprobante_ref,
                    "monto_bruto": monto_bruto,
                    "estado_conciliacion": "PENDIENTE",
                }
            )
            batch_sum = round(batch_sum + monto_bruto, 2)

        # Desfase de 1 a 2 días respecto a la fecha del lote
        op_date = batch_date + timedelta(days=rng.randint(1, 2))
        if batch_date < q4_start and op_date >= q4_start:
            op_date = date(2026, 9, 30)
        if op_date > date(2026, 12, 31):
            op_date = date(2026, 12, 31)

        if canal in ("YAPE", "PLIN"):
            comision_rate = 0.0
            medio_pago = "003"
        else:
            comision_rate = rng.uniform(0.0265, 0.0295)
            medio_pago = "005" if canal == "IZIPAY" else "006"

        monto_neto = round(batch_sum * (1.0 - comision_rate), 2)

        if canal == "YAPE":
            desc = f"ABONO YAPE VENTAS QR {batch_date.isoformat()} LOTE {batch_idx:03d}"
        elif canal == "PLIN":
            desc = f"ABONO PLIN INTERBANCARIO {batch_date.isoformat()} LOTE {batch_idx:03d}"
        elif canal == "IZIPAY":
            desc = f"LIQ IZIPAY COMERCIO NETO {batch_date.isoformat()} LOTE {batch_idx:03d}"
        else:
            desc = f"ABONO NIUBIZ VISANET NETO {batch_date.isoformat()} LOTE {batch_idx:03d}"

        abono_rows.append(
            {
                "company_ruc": ruc,
                "banco": comp["banco"],
                "numero_cuenta": comp["numero_cuenta"],
                "fecha_operacion": op_date.isoformat(),
                "numero_operacion": f"OP-POS-{abono_counter:06d}",
                "descripcion": desc,
                "ruc_contraparte": None,
                "moneda": "PEN",
                "tipo_movimiento": "ABONO",
                "monto": monto_neto,
                "medio_pago": medio_pago,
                "sire_purchase_id": None,
                "estado_conciliacion": "PENDIENTE",
            }
        )
        abono_counter += 1

    return pos_rows, abono_rows


def _fetch_unlinked_bancarized_purchases(
    conn: sqlite3.Connection,
) -> list[dict[str, Any]]:
    """Obtiene compras normales bancarizadas en PEN sin movimiento bancario asociado."""
    rows = conn.execute(
        """
        SELECT
            sp.id,
            sp.company_ruc,
            sp.fecha_emision,
            sp.tipo_cp,
            sp.serie,
            sp.numero,
            sp.ruc_proveedor,
            sp.razon_social_proveedor,
            sp.moneda,
            sp.total_cp,
            sp.medio_pago,
            sp.cuenta_gasto_final,
            COALESCE(
                (SELECT bt.banco FROM bank_transactions bt
                 WHERE bt.company_ruc = sp.company_ruc LIMIT 1),
                'BCP'
            ) AS banco,
            COALESCE(
                (SELECT bt.numero_cuenta FROM bank_transactions bt
                 WHERE bt.company_ruc = sp.company_ruc LIMIT 1),
                '191-0000000-0-00'
            ) AS numero_cuenta
        FROM sire_purchases sp
        WHERE sp.bancarizado = 1
          AND sp.moneda = 'PEN'
          AND sp.estado_conciliacion = 'PENDIENTE'
          AND COALESCE(sp.anomaly_type, '') NOT IN ('DUPLICADO', 'SIN_BANCARIZACION')
          AND NOT EXISTS (
              SELECT 1 FROM bank_transactions bt
              WHERE bt.sire_purchase_id = sp.id
                 OR (
                     bt.company_ruc = sp.company_ruc
                     AND bt.ruc_contraparte = sp.ruc_proveedor
                     AND bt.descripcion LIKE '%' || sp.serie || '-' || sp.numero || '%'
                 )
          )
        ORDER BY sp.fecha_emision, sp.id
        """
    ).fetchall()
    return [dict(row) for row in rows]


def _build_additional_cargos(
    conn: sqlite3.Connection,
    *,
    target_cargos: int = 80,
    seed: int = 2026,
) -> tuple[list[dict[str, Any]], int, int]:
    """Construye ~80 cargos bancarios realistas (detracciones 88/90% y comisión/ITF)."""
    existing_enriched = conn.execute(
        "SELECT COUNT(*) FROM bank_transactions WHERE numero_operacion LIKE 'OP-ENR-%'"
    ).fetchone()[0]
    if existing_enriched >= target_cargos:
        return [], 0, 0

    candidates = _fetch_unlinked_bancarized_purchases(conn)
    if not candidates:
        return [], 0, 0

    rng = random.Random(seed + 17)
    m1_9 = [c for c in candidates if int(c["fecha_emision"][5:7]) <= 9]
    m10_12 = [c for c in candidates if int(c["fecha_emision"][5:7]) >= 10]

    # Distribución proporcional ~75% meses 1-9 (60) y ~25% meses 10-12 (20)
    n_q4 = min(len(m10_12), round(target_cargos * 0.25))
    n_q1_q3 = min(len(m1_9), target_cargos - n_q4)

    def pick_subset(
        pool: list[dict[str, Any]],
        n_total: int,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        n_det_target = n_total // 2
        det_pool = [p for p in pool if float(p["total_cp"]) >= 700.0]
        det_selected = rng.sample(det_pool, k=min(n_det_target, len(det_pool)))
        det_ids = {p["id"] for p in det_selected}
        rem_pool = [p for p in pool if p["id"] not in det_ids]
        n_com_target = min(n_total - len(det_selected), len(rem_pool))
        com_selected = rng.sample(rem_pool, k=n_com_target)
        return det_selected, com_selected

    det_q13, com_q13 = pick_subset(m1_9, n_q1_q3)
    det_q4, com_q4 = pick_subset(m10_12, n_q4)

    det_all = det_q13 + det_q4
    com_all = com_q13 + com_q4

    cargos: list[dict[str, Any]] = []
    det_count = 0
    com_count = 0

    for idx, p in enumerate(det_all):
        emision = date.fromisoformat(p["fecha_emision"])
        max_date = date(2026, 9, 30) if emision.month <= 9 else date(2026, 12, 31)
        op_date = min(emision + timedelta(days=rng.randint(1, 10)), max_date)

        # Alternar entre 88% (detracción 12% servicios) y 90% (detracción 10%)
        cuenta = str(p.get("cuenta_gasto_final") or "")
        if cuenta.startswith(DETRACCION_12_PREFIXES):
            neto_factor = 0.88 if idx % 3 != 0 else 0.90
        else:
            neto_factor = 0.90 if idx % 2 == 0 else 0.88

        monto_neto = round(float(p["total_cp"]) * neto_factor, 2)
        medio_pago = p["medio_pago"]
        if rng.random() < 0.10:
            medio_pago = rng.choice(("001", "003"))

        razon_short = str(p["razon_social_proveedor"])[:24].strip()
        cp_code = f"{p['serie']}-{p['numero']}"
        cargos.append(
            {
                "company_ruc": p["company_ruc"],
                "banco": p["banco"],
                "numero_cuenta": p["numero_cuenta"],
                "fecha_operacion": op_date.isoformat(),
                "numero_operacion": f"OP-ENR-DET-{p['id']:05d}",
                "descripcion": f"PAGO NETO DETRAC {razon_short} {cp_code}",
                "ruc_contraparte": p["ruc_proveedor"],
                "moneda": p["moneda"],
                "tipo_movimiento": "CARGO",
                "monto": monto_neto,
                "medio_pago": medio_pago,
                "sire_purchase_id": None,
                "estado_conciliacion": "PENDIENTE",
            }
        )
        det_count += 1

    for p in com_all:
        emision = date.fromisoformat(p["fecha_emision"])
        max_date = date(2026, 9, 30) if emision.month <= 9 else date(2026, 12, 31)
        op_date = min(emision + timedelta(days=rng.randint(0, 7)), max_date)

        fee = round(rng.uniform(0.50, 12.00), 2)
        monto_con_comision = round(float(p["total_cp"]) + fee, 2)
        medio_pago = p["medio_pago"]
        if rng.random() < 0.10:
            medio_pago = rng.choice(("001", "003"))

        razon_short = str(p["razon_social_proveedor"])[:24].strip()
        cp_code = f"{p['serie']}-{p['numero']}"
        cargos.append(
            {
                "company_ruc": p["company_ruc"],
                "banco": p["banco"],
                "numero_cuenta": p["numero_cuenta"],
                "fecha_operacion": op_date.isoformat(),
                "numero_operacion": f"OP-ENR-COM-{p['id']:05d}",
                "descripcion": f"TRANSF PROV + ITF/COM {razon_short} {cp_code}",
                "ruc_contraparte": p["ruc_proveedor"],
                "moneda": p["moneda"],
                "tipo_movimiento": "CARGO",
                "monto": monto_con_comision,
                "medio_pago": medio_pago,
                "sire_purchase_id": None,
                "estado_conciliacion": "PENDIENTE",
            }
        )
        com_count += 1

    return cargos, det_count, com_count


def enrich_database(
    db_path: Path | str | None = None,
    *,
    target_pos_tickets: int = 350,
    target_extra_cargos: int = 80,
    seed: int = 2026,
) -> dict[str, Any]:
    """Amplía ``data/copiloto.db`` de forma idempotente con POS/Yape y cargos realistas."""
    resolved_db = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    with connection_scope(resolved_db) as conn:
        ensure_pos_sales_table(conn)
        companies = _fetch_target_companies(conn)
        if not companies:
            raise RuntimeError(
                "No se encontraron las empresas Restaurante/Ferretería en la BD. "
                "Ejecuta primero run_seed.py."
            )

        existing_pos = conn.execute("SELECT COUNT(*) FROM pos_sales").fetchone()[0]
        existing_pos_abonos = conn.execute(
            "SELECT COUNT(*) FROM bank_transactions WHERE numero_operacion LIKE 'OP-POS-%'"
        ).fetchone()[0]
        existing_abonos = conn.execute(
            "SELECT COUNT(*) FROM bank_transactions WHERE tipo_movimiento = 'ABONO'"
        ).fetchone()[0]
        existing_cargos = conn.execute(
            "SELECT COUNT(*) FROM bank_transactions WHERE tipo_movimiento = 'CARGO'"
        ).fetchone()[0]

        if existing_pos >= target_pos_tickets and existing_pos_abonos > 0:
            pos_rows, abono_rows = [], []
        else:
            pos_rows, abono_rows = _build_pos_sales_and_abonos(
                companies,
                target_tickets=target_pos_tickets,
                seed=seed,
            )
        cargo_rows, planned_det, planned_com = _build_additional_cargos(
            conn,
            target_cargos=target_extra_cargos,
            seed=seed,
        )

        # Inserción idempotente apoyada en claves UNIQUE
        if pos_rows:
            conn.executemany(
                """
                INSERT OR IGNORE INTO pos_sales (
                    company_ruc, fecha_venta, canal, comprobante_ref,
                    monto_bruto, estado_conciliacion
                )
                VALUES (
                    :company_ruc, :fecha_venta, :canal, :comprobante_ref,
                    :monto_bruto, :estado_conciliacion
                )
                """,
                pos_rows,
            )

        all_new_bank = abono_rows + cargo_rows
        if all_new_bank:
            conn.executemany(
                """
                INSERT OR IGNORE INTO bank_transactions (
                    company_ruc, banco, numero_cuenta, fecha_operacion,
                    numero_operacion, descripcion, ruc_contraparte, moneda,
                    tipo_movimiento, monto, medio_pago, sire_purchase_id,
                    estado_conciliacion
                )
                VALUES (
                    :company_ruc, :banco, :numero_cuenta, :fecha_operacion,
                    :numero_operacion, :descripcion, :ruc_contraparte, :moneda,
                    :tipo_movimiento, :monto, :medio_pago, :sire_purchase_id,
                    :estado_conciliacion
                )
                """,
                all_new_bank,
            )

        total_pos = conn.execute("SELECT COUNT(*) FROM pos_sales").fetchone()[0]
        total_abonos = conn.execute(
            "SELECT COUNT(*) FROM bank_transactions WHERE tipo_movimiento = 'ABONO'"
        ).fetchone()[0]
        total_cargos = conn.execute(
            "SELECT COUNT(*) FROM bank_transactions WHERE tipo_movimiento = 'CARGO'"
        ).fetchone()[0]
        total_det_enr = conn.execute(
            "SELECT COUNT(*) FROM bank_transactions WHERE numero_operacion LIKE 'OP-ENR-DET-%'"
        ).fetchone()[0]
        total_com_enr = conn.execute(
            "SELECT COUNT(*) FROM bank_transactions WHERE numero_operacion LIKE 'OP-ENR-COM-%'"
        ).fetchone()[0]

    return {
        "db_path": resolved_db,
        "pos_tickets_inserted": total_pos - existing_pos,
        "pos_tickets_total": total_pos,
        "abonos_inserted": total_abonos - existing_abonos,
        "abonos_total": total_abonos,
        "cargos_inserted": total_cargos - existing_cargos,
        "cargos_total": total_cargos,
        "detracciones_injected": planned_det,
        "detracciones_total_enriched": total_det_enr,
        "comisiones_injected": planned_com,
        "comisiones_total_enriched": total_com_enr,
    }


def main() -> None:
    _configure_utf8_stdout()
    parser = argparse.ArgumentParser(
        description="Enriquece data/copiloto.db de forma idempotente con POS/Yape y cargos realistas."
    )
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--pos-tickets", type=int, default=350)
    parser.add_argument("--extra-cargos", type=int, default=80)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    summary = enrich_database(
        db_path=args.db_path,
        target_pos_tickets=args.pos_tickets,
        target_extra_cargos=args.extra_cargos,
        seed=args.seed,
    )
    print("=" * 72)
    print("ENRIQUECIMIENTO BANCARIO (IDEMPOTENTE) COMPLETADO")
    print("=" * 72)
    print(f"Base de datos            : {summary['db_path']}")
    print(
        f"Tickets POS/Yape         : +{summary['pos_tickets_inserted']} nuevos "
        f"(total: {summary['pos_tickets_total']:,})"
    )
    print(
        f"Abonos POS/Yape (lotes)  : +{summary['abonos_inserted']} nuevos "
        f"(total: {summary['abonos_total']:,})"
    )
    print(
        f"Cargos adicionales       : +{summary['cargos_inserted']} nuevos "
        f"(total CARGO: {summary['cargos_total']:,})"
    )
    print(
        f"  - Detracciones (88/90%): {summary['detracciones_total_enriched']} en BD"
    )
    print(
        f"  - Comisiones/ITF       : {summary['comisiones_total_enriched']} en BD"
    )
    print("=" * 72)


if __name__ == "__main__":
    main()

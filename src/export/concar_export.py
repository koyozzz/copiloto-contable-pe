"""Exportador contable de compras SIRE clasificadas a formato carga masiva CONCAR (.xlsx)."""

from __future__ import annotations

from datetime import date
from pathlib import Path
import sqlite3
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet

from src.core.database import DEFAULT_DB_PATH, PROJECT_ROOT, connection_scope

DEFAULT_EXPORTS_DIR = PROJECT_ROOT / "data" / "exports"
CONCAR_SUBDIARIO_COMPRAS = "11"
CONCAR_CUENTA_IGV = "40111"
CONCAR_CUENTA_CXP = "4212"
BALANCE_TOLERANCE = 0.01

TIPO_DOC_CONCAR_MAP: dict[str, str] = {
    "01": "FT",
    "02": "RH",
    "03": "BV",
    "07": "NC",
    "08": "ND",
    "14": "RC",
}

CONCAR_COLUMNS = [
    "Subdiario",
    "Comprobante",
    "Fecha",
    "Cuenta",
    "Anexo_RUC",
    "Moneda",
    "Tipo_Cambio",
    "Debe_PEN",
    "Haber_PEN",
    "Debe_USD",
    "Haber_USD",
    "Tipo_Doc",
    "Serie_Numero",
    "Glosa",
]

MANUAL_REVIEW_COLUMNS = [
    "ID",
    "Rubro",
    "Periodo",
    "Fecha_Emision",
    "Tipo_CP",
    "Serie",
    "Numero",
    "RUC_Proveedor",
    "Razon_Social_Proveedor",
    "Moneda",
    "Tipo_Cambio",
    "Base_Imponible",
    "IGV",
    "Total_CP",
    "Glosa_Items",
    "Cuenta_Sugerida",
    "Cuenta_Destino_Pred",
    "Confianza_Pct",
    "Estado_Revision",
    "Cuenta_Validada_Manual",
]


def _format_concar_date(fecha_iso: str) -> str:
    return date.fromisoformat(str(fecha_iso)[:10]).strftime("%d/%m/%Y")


def _format_glosa(razon_social: str, glosa_items: str, max_len: int = 80) -> str:
    proveedor_short = str(razon_social or "").strip()[:24]
    detalle = " ".join(str(glosa_items or "").split())
    combined = f"{proveedor_short} | {detalle}" if proveedor_short else detalle
    return combined[:max_len]


def _resolve_expense_account(record: dict[str, Any]) -> str:
    estado = str(record.get("estado_revision") or "").lower()
    if estado == "validado" and record.get("cuenta_gasto_final"):
        return str(record["cuenta_gasto_final"]).strip()
    cuenta = (
        record.get("cuenta_gasto_pred")
        or record.get("cuenta_gasto_sugerida")
        or record.get("cuenta_gasto_final")
    )
    if not cuenta:
        raise ValueError(
            f"El registro id={record.get('id')} no tiene cuenta contable asignada."
        )
    return str(cuenta).strip()


def _normalize_tipo_cp(value: Any) -> str:
    raw = str(value or "").strip()
    return raw.zfill(2) if raw.isdigit() and len(raw) == 1 else raw


def _is_credit_note(record: dict[str, Any]) -> bool:
    """Identifica Notas de Crédito (tipo_cp == '07') o comprobantes con importe negativo."""
    tipo_cp = _normalize_tipo_cp(record.get("tipo_cp"))
    total = float(record.get("total_cp") or 0.0)
    base = float(record.get("base_imponible") or 0.0)
    return tipo_cp == "07" or total < 0.0 or base < 0.0


def _compute_pen_usd_amounts(
    record: dict[str, Any],
) -> tuple[dict[str, float], dict[str, float]]:
    base = abs(float(record.get("base_imponible") or 0.0)) + abs(
        float(record.get("otros_tributos") or 0.0)
    )
    igv = abs(float(record.get("igv") or 0.0))
    total = abs(float(record.get("total_cp") or 0.0))
    moneda = str(record.get("moneda") or "PEN").upper()
    tc = abs(float(record.get("tipo_cambio") or 1.0)) or 1.0

    if moneda == "PEN":
        pen = {
            "base": round(base, 2),
            "igv": round(igv, 2),
            "total": round(total, 2),
        }
        usd = {"base": 0.0, "igv": 0.0, "total": 0.0}
        return pen, usd

    usd = {
        "base": round(base, 2),
        "igv": round(igv, 2),
        "total": round(total, 2),
    }
    base_pen = round(base * tc, 2)
    igv_pen = round(igv * tc, 2)
    total_pen = round(total * tc, 2)

    drift_pen = round((base_pen + igv_pen) - total_pen, 2)
    if 0 < abs(drift_pen) <= BALANCE_TOLERANCE:
        total_pen = round(base_pen + igv_pen, 2)

    pen = {"base": base_pen, "igv": igv_pen, "total": total_pen}
    return pen, usd


def build_concar_asiento_lines(
    record: dict[str, Any],
    comprobante_nro: str,
) -> list[dict[str, Any]]:
    """Genera líneas por partida doble de un comprobante de compra CONCAR y valida el cuadre.

    En Notas de Crédito (``tipo_cp == '07'`` o importes negativos), invierte Debe/Haber
    (cargando ``4212`` y abonando gasto + ``40111``) con importes positivos para mantener
    el cuadre contable estricto en carga masiva CONCAR. En Notas de Débito (``08``),
    conserva el sentido normal de compra con ``Tipo_Doc = 'ND'``.
    """
    cuenta_gasto = _resolve_expense_account(record)
    pen, usd = _compute_pen_usd_amounts(record)
    is_nc = _is_credit_note(record)

    fecha_fmt = _format_concar_date(record["fecha_emision"])
    anexo_ruc = str(record["ruc_proveedor"])
    moneda = str(record.get("moneda") or "PEN").upper()
    tipo_cambio = round(abs(float(record.get("tipo_cambio") or 1.0)) or 1.0, 3)
    tipo_cp = _normalize_tipo_cp(record.get("tipo_cp"))
    tipo_doc = TIPO_DOC_CONCAR_MAP.get(tipo_cp, tipo_cp)
    serie_numero = f"{record['serie']}-{record['numero']}"
    glosa = _format_glosa(
        str(record.get("razon_social_proveedor") or ""),
        str(record.get("glosa_items") or ""),
    )

    def make_line(
        cuenta: str,
        debe_pen: float,
        haber_pen: float,
        debe_usd: float,
        haber_usd: float,
    ) -> dict[str, Any]:
        return {
            "Subdiario": CONCAR_SUBDIARIO_COMPRAS,
            "Comprobante": comprobante_nro,
            "Fecha": fecha_fmt,
            "Cuenta": cuenta,
            "Anexo_RUC": anexo_ruc,
            "Moneda": moneda,
            "Tipo_Cambio": tipo_cambio,
            "Debe_PEN": debe_pen,
            "Haber_PEN": haber_pen,
            "Debe_USD": debe_usd,
            "Haber_USD": haber_usd,
            "Tipo_Doc": tipo_doc,
            "Serie_Numero": serie_numero,
            "Glosa": glosa,
        }

    has_igv = pen["igv"] > 0.0 or usd["igv"] > 0.0
    lines: list[dict[str, Any]] = []

    if is_nc:
        lines.append(
            make_line(CONCAR_CUENTA_CXP, pen["total"], 0.0, usd["total"], 0.0)
        )
        lines.append(
            make_line(cuenta_gasto, 0.0, pen["base"], 0.0, usd["base"])
        )
        if has_igv:
            lines.append(
                make_line(CONCAR_CUENTA_IGV, 0.0, pen["igv"], 0.0, usd["igv"])
            )
    else:
        lines.append(
            make_line(cuenta_gasto, pen["base"], 0.0, usd["base"], 0.0)
        )
        if has_igv:
            lines.append(
                make_line(CONCAR_CUENTA_IGV, pen["igv"], 0.0, usd["igv"], 0.0)
            )
        lines.append(
            make_line(CONCAR_CUENTA_CXP, 0.0, pen["total"], 0.0, usd["total"])
        )

    sum_debe_pen = round(sum(line["Debe_PEN"] for line in lines), 2)
    sum_haber_pen = round(sum(line["Haber_PEN"] for line in lines), 2)
    sum_debe_usd = round(sum(line["Debe_USD"] for line in lines), 2)
    sum_haber_usd = round(sum(line["Haber_USD"] for line in lines), 2)

    if (
        abs(sum_debe_pen - sum_haber_pen) > BALANCE_TOLERANCE
        or abs(sum_debe_usd - sum_haber_usd) > BALANCE_TOLERANCE
    ):
        raise ValueError(
            f"Asiento descuadrado en comprobante {serie_numero} (id={record.get('id')}): "
            f"PEN Debe={sum_debe_pen} Haber={sum_haber_pen} | "
            f"USD Debe={sum_debe_usd} Haber={sum_haber_usd}"
        )

    return lines


def fetch_classified_purchases(
    conn: sqlite3.Connection,
    company_ruc: str,
    periodo: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Obtiene compras clasificadas de SQLite (JOIN companies) separadas por estado."""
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
            sp.cuenta_gasto_pred,
            sp.cuenta_gasto_sugerida,
            sp.cuenta_destino_pred,
            sp.confianza,
            sp.confianza_modelo,
            sp.estado_revision,
            sp.cuenta_gasto_final
        FROM sire_purchases sp
        JOIN companies c ON c.company_ruc = sp.company_ruc
        WHERE sp.company_ruc = ?
          AND sp.periodo = ?
          AND sp.estado_revision IN ('auto', 'validado', 'revisar')
        ORDER BY sp.fecha_emision, sp.id
        """,
        (company_ruc, periodo),
    ).fetchall()

    approved: list[dict[str, Any]] = []
    manual_review: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        estado = str(item.get("estado_revision") or "").lower()
        if estado in ("auto", "validado"):
            approved.append(item)
        elif estado == "revisar":
            manual_review.append(item)
    return approved, manual_review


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

    for col_idx, col_name in enumerate(columns, start=1):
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
            ws.cell(row=row_idx, column=col_idx).number_format = num_fmt

    for col_idx, col_name in enumerate(columns, start=1):
        max_len = len(col_name)
        for row_idx in range(2, ws.max_row + 1):
            val = ws.cell(row=row_idx, column=col_idx).value
            if val is not None:
                max_len = max(max_len, len(str(val)))
        ws.column_dimensions[get_column_letter(col_idx)].width = min(
            max(max_len + 3, 12), 48
        )


def export_concar_compras(
    company_ruc: str,
    periodo: str,
    *,
    db_path: Path | str | None = None,
    output_path: Path | str | None = None,
) -> dict[str, Any]:
    """Exporta asientos de compras CONCAR (.xlsx) y hoja REVISION_MANUAL desde SQLite."""
    with connection_scope(db_path or DEFAULT_DB_PATH) as conn:
        approved, manual_review = fetch_classified_purchases(
            conn, company_ruc=company_ruc, periodo=periodo
        )

    month_prefix = periodo[4:6] if len(periodo) == 6 else "00"
    concar_rows: list[dict[str, Any]] = []
    asientos_cuadrados = 0

    for idx, record in enumerate(approved, start=1):
        comprobante_nro = f"{month_prefix}{idx:04d}"
        lines = build_concar_asiento_lines(record, comprobante_nro=comprobante_nro)
        concar_rows.extend(lines)
        asientos_cuadrados += 1

    wb = Workbook()
    ws_concar = wb.active
    ws_concar.title = "ASIENTOS_CONCAR"
    ws_concar.append(CONCAR_COLUMNS)
    for row_data in concar_rows:
        ws_concar.append([row_data[col] for col in CONCAR_COLUMNS])

    _style_worksheet(
        ws_concar,
        CONCAR_COLUMNS,
        {
            "Tipo_Cambio": "0.000",
            "Debe_PEN": "#,##0.00",
            "Haber_PEN": "#,##0.00",
            "Debe_USD": "#,##0.00",
            "Haber_USD": "#,##0.00",
        },
    )

    ws_review = wb.create_sheet(title="REVISION_MANUAL")
    ws_review.append(MANUAL_REVIEW_COLUMNS)
    for rec in manual_review:
        cuenta_sug = rec.get("cuenta_gasto_pred") or rec.get("cuenta_gasto_sugerida")
        conf_val = (
            rec["confianza"]
            if rec.get("confianza") is not None
            else rec.get("confianza_modelo")
        )
        ws_review.append(
            [
                rec["id"],
                rec.get("rubro", ""),
                rec["periodo"],
                rec["fecha_emision"],
                rec["tipo_cp"],
                rec["serie"],
                rec["numero"],
                rec["ruc_proveedor"],
                rec["razon_social_proveedor"],
                rec["moneda"],
                round(float(rec["tipo_cambio"] or 1.0), 3),
                round(float(rec["base_imponible"] or 0.0), 2),
                round(float(rec["igv"] or 0.0), 2),
                round(float(rec["total_cp"] or 0.0), 2),
                rec["glosa_items"],
                cuenta_sug,
                rec.get("cuenta_destino_pred"),
                round(float(conf_val or 0.0), 4),
                rec["estado_revision"],
                "",
            ]
        )

    _style_worksheet(
        ws_review,
        MANUAL_REVIEW_COLUMNS,
        {
            "Tipo_Cambio": "0.000",
            "Base_Imponible": "#,##0.00",
            "IGV": "#,##0.00",
            "Total_CP": "#,##0.00",
            "Confianza_Pct": "0.00%",
        },
    )

    resolved_output = (
        Path(output_path)
        if output_path is not None
        else DEFAULT_EXPORTS_DIR / f"concar_compras_{company_ruc}_{periodo}.xlsx"
    )
    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    wb.save(resolved_output)

    total_debe_pen = round(sum(r["Debe_PEN"] for r in concar_rows), 2)
    total_haber_pen = round(sum(r["Haber_PEN"] for r in concar_rows), 2)
    total_debe_usd = round(sum(r["Debe_USD"] for r in concar_rows), 2)
    total_haber_usd = round(sum(r["Haber_USD"] for r in concar_rows), 2)

    return {
        "excel_path": resolved_output,
        "company_ruc": company_ruc,
        "periodo": periodo,
        "total_facturas": len(approved) + len(manual_review),
        "auto_aprobadas": sum(1 for r in approved if r["estado_revision"] == "auto"),
        "validadas": sum(1 for r in approved if r["estado_revision"] == "validado"),
        "clasificadas_exportadas": len(approved),
        "revision_manual": len(manual_review),
        "asientos_generados": len(approved),
        "asientos_cuadrados": asientos_cuadrados,
        "lineas_contables": len(concar_rows),
        "total_debe_pen": total_debe_pen,
        "total_haber_pen": total_haber_pen,
        "total_debe_usd": total_debe_usd,
        "total_haber_usd": total_haber_usd,
    }

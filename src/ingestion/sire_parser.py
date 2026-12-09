"""Ingesta real de Propuesta RCE del SIRE (.txt/.zip) y XML UBL 2.1 de SUNAT.

Convierte archivos reales peruanos al esquema exacto de ``sire_purchases`` en
``src/core/database.py`` y enriquece ``glosa_items`` con las descripciones de
línea (``<cbc:Description>``) extraídas mediante ``lxml`` de comprobantes
electrónicos XML UBL 2.1 (``Invoice`` / ``CreditNote`` / ``DebitNote``).
"""

from __future__ import annotations

import csv
from datetime import datetime
import io
from pathlib import Path
import re
import sqlite3
from typing import Any, Sequence
import unicodedata
import zipfile

from lxml import etree
import pandas as pd

from src.core.database import upsert_company

UBL_NAMESPACES: dict[str, str] = {
    "cbc": "urn:oasis:names:specification:ubl:schema:xsd:CommonBasicComponents-2",
    "cac": "urn:oasis:names:specification:ubl:schema:xsd:CommonAggregateComponents-2",
}

NON_BANCARIZED_MEDIOS = {"008", "009", "EFECTIVO", "10"}

SIRE_CANONICAL_COLUMNS: list[str] = [
    "company_ruc",
    "periodo",
    "fecha_emision",
    "fecha_vencimiento",
    "tipo_cp",
    "serie",
    "numero",
    "ruc_proveedor",
    "razon_social_proveedor",
    "moneda",
    "tipo_cambio",
    "base_imponible",
    "igv",
    "otros_tributos",
    "total_cp",
    "glosa_items",
    "medio_pago",
    "bancarizado",
    "cuenta_gasto_final",
    "estado_conciliacion",
    "is_anomaly",
    "anomaly_type",
]


def _normalize_header(text: str) -> str:
    clean = unicodedata.normalize("NFKD", str(text or ""))
    clean = "".join(ch for ch in clean if not unicodedata.combining(ch))
    clean = clean.lower().strip()
    clean = re.sub(r"[^a-z0-9]+", "_", clean).strip("_")
    return clean


def _decode_bytes(raw: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace")


def _parse_date_iso(value: Any, *, allow_none: bool = False) -> str | None:
    text = str(value or "").strip()
    if not text or text.lower() in {"nan", "none", "null", "-"}:
        if allow_none:
            return None
        raise ValueError(f"Fecha de emisión vacía o inválida: {value!r}")

    for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y", "%Y/%m/%d"):
        try:
            return datetime.strptime(text[:10], fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue

    parsed = pd.to_datetime(text, dayfirst=True, errors="coerce")
    if pd.isna(parsed):
        if allow_none:
            return None
        raise ValueError(f"No se pudo interpretar la fecha SIRE: {value!r}")
    return parsed.strftime("%Y-%m-%d")


def _parse_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "-"}:
        return default
    text = text.replace(",", "").replace("S/", "").replace("$", "").strip()
    try:
        return float(text)
    except ValueError:
        return default


def _normalize_tipo_cp(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return "01"
    if text.isdigit() and len(text) == 1:
        return text.zfill(2)
    return text.zfill(2) if text.isdigit() else text.upper()


def _normalize_numero_match(value: Any) -> str:
    text = str(value or "").strip().upper()
    stripped = text.lstrip("0")
    return stripped if stripped else ("0" if text else "")


def _infer_bancarizado(medio_pago: str | None, *, explicit_val: Any = None) -> int:
    if explicit_val is not None and str(explicit_val).strip() != "":
        try:
            return 1 if int(float(str(explicit_val).strip())) == 1 else 0
        except ValueError:
            pass
    if medio_pago is None:
        return 1
    code = str(medio_pago).strip().upper()
    return 0 if code in NON_BANCARIZED_MEDIOS else 1


def _extract_sire_texts_from_input(
    source: Path | str | bytes,
    *,
    filename: str | None = None,
) -> list[str]:
    if isinstance(source, (Path, str)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"No existe el archivo SIRE: {path}")
        raw_bytes = path.read_bytes()
        eff_name = filename or path.name
    else:
        raw_bytes = bytes(source)
        eff_name = filename or ""

    is_zip = eff_name.lower().endswith(".zip") or raw_bytes[:4] == b"PK\x03\x04"
    if not is_zip:
        return [_decode_bytes(raw_bytes)]

    texts: list[str] = []
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        for member in zf.infolist():
            if member.is_dir() or "__MACOSX" in member.filename:
                continue
            if member.filename.lower().endswith((".txt", ".csv")):
                texts.append(_decode_bytes(zf.read(member)))
    if not texts:
        raise ValueError(
            f"El archivo ZIP {eff_name or '<bytes>'} no contiene archivos .txt/.csv del SIRE."
        )
    return texts


def _map_headered_columns(headers: list[str]) -> dict[str, list[int]]:
    """Mapea encabezados estándar SUNAT SIRE RCE a índices de columna."""
    norm_headers = [_normalize_header(h) for h in headers]
    mapping: dict[str, list[int]] = {}

    alias_rules: list[tuple[str, tuple[str, ...]]] = [
        ("company_ruc", ("company_ruc", "ruc_empresa", "ruc_contribuyente", "ruc_generador", "ruc")),
        ("periodo", ("periodo", "periodo_tributario", "period")),
        ("fecha_emision", ("fecha_de_emision", "fecha_emision", "fec_emision")),
        ("fecha_vencimiento", ("fecha_vcto_pago", "fecha_vencimiento", "fecha_vcto")),
        ("tipo_cp", ("tipo_cp_doc", "tipo_cp", "tipo_comprobante", "tipo_doc")),
        ("serie", ("serie_del_cdp", "serie_cp", "serie_cdp", "serie")),
        ("numero", ("nro_cp_o_doc_nro_inicial_rango", "nro_cp", "numero_cp", "nro_comprobante", "numero")),
        ("ruc_proveedor", ("nro_doc_identidad", "ruc_proveedor", "nro_doc_identidad_proveedor", "ruc_prov")),
        ("razon_social_proveedor", ("razon_social_proveedor", "razon_social_prov", "nombre_proveedor", "apellidos_nombres_razon_social", "apellidos_y_nombres_o_razon_social")),
        ("bi_gravado_dg", ("bi_gravado_dg", "base_imponible")),
        ("bi_gravado_dgng", ("bi_gravado_dgng",)),
        ("bi_gravado_dng", ("bi_gravado_dng",)),
        ("valor_adq_ng", ("valor_adq_ng", "valor_no_gravado")),
        ("igv_dg", ("igv_ipm_dg", "igv")),
        ("igv_dgng", ("igv_ipm_dgng",)),
        ("igv_dng", ("igv_ipm_dng",)),
        ("isc", ("isc",)),
        ("icbper", ("icbper",)),
        ("otros_tributos", ("otros_trib_cargos", "otros_tributos", "otros_cargos")),
        ("total_cp", ("total_cp", "importe_total")),
        ("moneda", ("moneda", "codigo_moneda")),
        ("tipo_cambio", ("tipo_de_cambio", "tipo_cambio")),
        ("glosa_items", ("glosa_items", "glosa", "descripcion", "detalle")),
        ("medio_pago", ("medio_pago", "cod_medio_pago")),
        ("bancarizado", ("bancarizado",)),
        ("cuenta_gasto_final", ("cuenta_gasto_final", "cuenta_contable")),
    ]

    for idx, col in enumerate(norm_headers):
        for canonical, aliases in alias_rules:
            if col in aliases:
                mapping.setdefault(canonical, []).append(idx)
                break

    return mapping


def _is_headerless_sire_row(fields: list[str]) -> bool:
    if len(fields) < 14:
        return False
    first = fields[0].strip()
    third = fields[2].strip()
    return first.isdigit() and len(first) == 11 and third.isdigit() and len(third) == 6


def _parse_sire_text_block(
    text: str,
    *,
    default_company_ruc: str | None = None,
) -> list[dict[str, Any]]:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []

    delimiter = "|" if "|" in lines[0] else (";" if ";" in lines[0] else ",")
    reader = csv.reader(lines, delimiter=delimiter)
    rows = [row for row in reader if any(cell.strip() for cell in row)]
    if not rows:
        return []

    first_row = [c.strip() for c in rows[0]]
    headerless = _is_headerless_sire_row(first_row)

    if headerless:
        # Formato posicional estándar Anexo 11 Propuesta RCE SUNAT
        col_map: dict[str, list[int]] = {
            "company_ruc": [0],
            "periodo": [2],
            "fecha_emision": [4],
            "fecha_vencimiento": [5],
            "tipo_cp": [6],
            "serie": [7],
            "numero": [9],
            "ruc_proveedor": [12],
            "razon_social_proveedor": [13],
            "bi_gravado_dg": [14],
            "igv_dg": [15],
            "bi_gravado_dgng": [16],
            "igv_dgng": [17],
            "bi_gravado_dng": [18],
            "igv_dng": [19],
            "valor_adq_ng": [20],
            "isc": [21],
            "icbper": [22],
            "otros_tributos": [23],
            "total_cp": [24],
            "moneda": [25],
            "tipo_cambio": [26],
        }
        data_rows = rows
    else:
        col_map = _map_headered_columns(first_row)
        data_rows = rows[1:]

    def get_val(row: list[str], key: str, *, pick_last: bool = False) -> str:
        idxs = col_map.get(key)
        if not idxs:
            return ""
        idx = idxs[-1] if pick_last else idxs[0]
        return row[idx].strip() if idx < len(row) else ""

    parsed_records: list[dict[str, Any]] = []
    for row in data_rows:
        company_ruc = get_val(row, "company_ruc") or (default_company_ruc or "")
        if not company_ruc:
            raise ValueError(
                "No se encontró RUC de la empresa en el archivo SIRE y no se especificó default_company_ruc."
            )

        fecha_emision = _parse_date_iso(get_val(row, "fecha_emision"))
        assert fecha_emision is not None
        fecha_vencimiento = _parse_date_iso(
            get_val(row, "fecha_vencimiento"), allow_none=True
        )
        periodo = get_val(row, "periodo") or fecha_emision[:7].replace("-", "")
        tipo_cp = _normalize_tipo_cp(get_val(row, "tipo_cp"))
        serie = get_val(row, "serie").upper()
        numero = get_val(row, "numero")
        ruc_proveedor = get_val(row, "ruc_proveedor")
        # En SIRE real la razón social del proveedor aparece después de RUC proveedor (última coincidencia)
        razon_social_proveedor = get_val(
            row, "razon_social_proveedor", pick_last=True
        )

        base_imponible = round(
            _parse_float(get_val(row, "bi_gravado_dg"))
            + _parse_float(get_val(row, "bi_gravado_dgng"))
            + _parse_float(get_val(row, "bi_gravado_dng"))
            + _parse_float(get_val(row, "valor_adq_ng")),
            2,
        )
        igv = round(
            _parse_float(get_val(row, "igv_dg"))
            + _parse_float(get_val(row, "igv_dgng"))
            + _parse_float(get_val(row, "igv_dng")),
            2,
        )
        otros_tributos = round(
            _parse_float(get_val(row, "isc"))
            + _parse_float(get_val(row, "icbper"))
            + _parse_float(get_val(row, "otros_tributos")),
            2,
        )
        total_raw = get_val(row, "total_cp")
        total_cp = (
            round(_parse_float(total_raw), 2)
            if total_raw != ""
            else round(base_imponible + igv + otros_tributos, 2)
        )

        moneda = (get_val(row, "moneda") or "PEN").upper()
        tc_val = _parse_float(get_val(row, "tipo_cambio"), default=1.0)
        if tc_val <= 0.0:
            tc_val = 1.0
        tipo_cambio = 1.0 if moneda == "PEN" else round(tc_val, 3)

        medio_pago_raw = get_val(row, "medio_pago")
        medio_pago = medio_pago_raw if medio_pago_raw else "003"
        bancarizado = _infer_bancarizado(
            medio_pago, explicit_val=get_val(row, "bancarizado")
        )

        glosa = get_val(row, "glosa_items")
        if not glosa:
            glosa = f"Compra {tipo_cp} {serie}-{numero} - {razon_social_proveedor}".strip()

        cuenta_final = get_val(row, "cuenta_gasto_final") or None

        parsed_records.append(
            {
                "company_ruc": company_ruc,
                "periodo": periodo,
                "fecha_emision": fecha_emision,
                "fecha_vencimiento": fecha_vencimiento,
                "tipo_cp": tipo_cp,
                "serie": serie,
                "numero": numero,
                "ruc_proveedor": ruc_proveedor,
                "razon_social_proveedor": razon_social_proveedor,
                "moneda": moneda,
                "tipo_cambio": tipo_cambio,
                "base_imponible": base_imponible,
                "igv": igv,
                "otros_tributos": otros_tributos,
                "total_cp": total_cp,
                "glosa_items": glosa,
                "medio_pago": medio_pago,
                "bancarizado": bancarizado,
                "cuenta_gasto_final": cuenta_final,
                "estado_conciliacion": "PENDIENTE",
                "is_anomaly": 0,
                "anomaly_type": None,
            }
        )

    return parsed_records


def parse_sire_rce(
    source: Path | str | bytes,
    *,
    filename: str | None = None,
    default_company_ruc: str | None = None,
) -> pd.DataFrame:
    """Lee una propuesta RCE del SIRE (.txt o .zip separado por '|') a DataFrame."""
    texts = _extract_sire_texts_from_input(source, filename=filename)
    records: list[dict[str, Any]] = []
    for txt in texts:
        records.extend(
            _parse_sire_text_block(txt, default_company_ruc=default_company_ruc)
        )
    if not records:
        return pd.DataFrame(columns=SIRE_CANONICAL_COLUMNS)
    return pd.DataFrame(records, columns=SIRE_CANONICAL_COLUMNS)


def parse_ubl_xml(xml_source: Path | str | bytes) -> dict[str, Any]:
    """Extrae metadatos y descripciones UBL 2.1 SUNAT usando ``lxml``."""
    if isinstance(xml_source, (Path, str)):
        raw_bytes = Path(xml_source).read_bytes()
    else:
        raw_bytes = bytes(xml_source)

    parser = etree.XMLParser(resolve_entities=False, no_network=True, recover=False)
    root = etree.fromstring(raw_bytes, parser=parser)
    local_root = etree.QName(root).localname

    def xpath_first(xpath_expr: str) -> str:
        nodes = root.xpath(xpath_expr, namespaces=UBL_NAMESPACES)
        for node in nodes:
            if isinstance(node, str):
                val = node.strip()
            else:
                val = (node.text or "").strip()
            if val:
                return val
        return ""

    doc_id = xpath_first("./cbc:ID")
    if "-" in doc_id:
        serie_raw, numero_raw = doc_id.split("-", 1)
    else:
        serie_raw, numero_raw = "", doc_id

    if local_root == "CreditNote":
        default_tipo = "07"
        tipo_code = xpath_first("./cbc:CreditNoteTypeCode")
        line_xpath = ".//cac:CreditNoteLine//cbc:Description"
    elif local_root == "DebitNote":
        default_tipo = "08"
        tipo_code = xpath_first("./cbc:DebitNoteTypeCode")
        line_xpath = ".//cac:DebitNoteLine//cbc:Description"
    else:
        default_tipo = "01"
        tipo_code = xpath_first("./cbc:InvoiceTypeCode")
        line_xpath = ".//cac:InvoiceLine//cbc:Description"

    tipo_cp = _normalize_tipo_cp(tipo_code or default_tipo)
    ruc_proveedor = xpath_first(
        "./cac:AccountingSupplierParty//cac:PartyIdentification/cbc:ID"
    )
    razon_social_proveedor = xpath_first(
        "./cac:AccountingSupplierParty//cac:PartyLegalEntity/cbc:RegistrationName"
    ) or xpath_first("./cac:AccountingSupplierParty//cac:PartyName/cbc:Name")
    company_ruc = xpath_first(
        "./cac:AccountingCustomerParty//cac:PartyIdentification/cbc:ID"
    )
    fecha_emision = xpath_first("./cbc:IssueDate")
    moneda = xpath_first("./cbc:DocumentCurrencyCode") or "PEN"
    medio_pago = xpath_first("./cac:PaymentMeans/cbc:PaymentMeansCode")

    desc_nodes = root.xpath(line_xpath, namespaces=UBL_NAMESPACES)
    descriptions: list[str] = []
    for node in desc_nodes:
        txt = " ".join("".join(node.itertext()).split())
        if txt:
            descriptions.append(txt)

    glosa_items = " | ".join(descriptions)

    return {
        "company_ruc": company_ruc,
        "ruc_proveedor": ruc_proveedor,
        "razon_social_proveedor": razon_social_proveedor,
        "tipo_cp": tipo_cp,
        "serie": serie_raw.strip().upper(),
        "numero": numero_raw.strip(),
        "fecha_emision": fecha_emision,
        "moneda": moneda.upper(),
        "medio_pago": medio_pago or None,
        "glosa_items": glosa_items,
        "items_count": len(descriptions),
    }


def enrich_sire_with_xmls(
    sire_df: pd.DataFrame,
    xml_sources: Sequence[Path | str | bytes],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Cruza comprobantes XML UBL 2.1 por (ruc_proveedor, tipo_cp, serie, numero)."""
    work = sire_df.copy()
    if work.empty or not xml_sources:
        return work, {"xml_parsed": 0, "xml_matched": 0}

    exact_index: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    norm_index: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    parsed_count = 0

    for src in xml_sources:
        xml_data = parse_ubl_xml(src)
        parsed_count += 1
        ruc_p = str(xml_data["ruc_proveedor"]).strip()
        t_cp = _normalize_tipo_cp(xml_data["tipo_cp"])
        ser = str(xml_data["serie"]).strip().upper()
        num = str(xml_data["numero"]).strip()
        exact_index[(ruc_p, t_cp, ser, num)] = xml_data
        norm_index[(ruc_p, t_cp, ser, _normalize_numero_match(num))] = xml_data

    matched_count = 0
    for idx, row in work.iterrows():
        ruc_p = str(row["ruc_proveedor"]).strip()
        t_cp = _normalize_tipo_cp(row["tipo_cp"])
        ser = str(row["serie"]).strip().upper()
        num = str(row["numero"]).strip()

        xml_match = exact_index.get((ruc_p, t_cp, ser, num))
        if xml_match is None:
            xml_match = norm_index.get(
                (ruc_p, t_cp, ser, _normalize_numero_match(num))
            )
        if xml_match is None:
            continue

        matched_count += 1
        if xml_match["glosa_items"]:
            work.at[idx, "glosa_items"] = xml_match["glosa_items"]
        if not str(row.get("razon_social_proveedor") or "").strip() and xml_match["razon_social_proveedor"]:
            work.at[idx, "razon_social_proveedor"] = xml_match["razon_social_proveedor"]
        if xml_match.get("medio_pago"):
            mp = str(xml_match["medio_pago"]).strip()
            work.at[idx, "medio_pago"] = mp
            work.at[idx, "bancarizado"] = _infer_bancarizado(mp)

    return work, {"xml_parsed": parsed_count, "xml_matched": matched_count}


def upsert_sire_purchases(
    conn: sqlite3.Connection,
    sire_df: pd.DataFrame,
    *,
    default_rubro: str = "COMERCIO_GENERAL",
) -> pd.DataFrame:
    """Inserta o actualiza compras SIRE en SQLite y devuelve el DataFrame con sus IDs."""
    if sire_df.empty:
        return sire_df.copy()

    work = sire_df.copy()
    existing_companies = {
        row["company_ruc"]
        for row in conn.execute("SELECT company_ruc FROM companies").fetchall()
    }
    for company_ruc in sorted(set(work["company_ruc"].astype(str))):
        if company_ruc not in existing_companies:
            upsert_company(
                conn,
                company_ruc=company_ruc,
                razon_social=f"EMPRESA {company_ruc}",
                rubro=default_rubro,
            )

    records = work[SIRE_CANONICAL_COLUMNS].to_dict(orient="records")
    conn.executemany(
        """
        INSERT INTO sire_purchases (
            company_ruc, periodo, fecha_emision, fecha_vencimiento,
            tipo_cp, serie, numero, ruc_proveedor, razon_social_proveedor,
            moneda, tipo_cambio, base_imponible, igv, otros_tributos,
            total_cp, glosa_items, medio_pago, bancarizado,
            cuenta_gasto_final, estado_conciliacion, is_anomaly, anomaly_type
        )
        VALUES (
            :company_ruc, :periodo, :fecha_emision, :fecha_vencimiento,
            :tipo_cp, :serie, :numero, :ruc_proveedor, :razon_social_proveedor,
            :moneda, :tipo_cambio, :base_imponible, :igv, :otros_tributos,
            :total_cp, :glosa_items, :medio_pago, :bancarizado,
            :cuenta_gasto_final, :estado_conciliacion, :is_anomaly, :anomaly_type
        )
        ON CONFLICT(company_ruc, ruc_proveedor, tipo_cp, serie, numero) DO UPDATE SET
            periodo = excluded.periodo,
            fecha_emision = excluded.fecha_emision,
            fecha_vencimiento = excluded.fecha_vencimiento,
            razon_social_proveedor = excluded.razon_social_proveedor,
            moneda = excluded.moneda,
            tipo_cambio = excluded.tipo_cambio,
            base_imponible = excluded.base_imponible,
            igv = excluded.igv,
            otros_tributos = excluded.otros_tributos,
            total_cp = excluded.total_cp,
            glosa_items = excluded.glosa_items,
            medio_pago = excluded.medio_pago,
            bancarizado = excluded.bancarizado
        """,
        records,
    )

    fetched_rows: list[dict[str, Any]] = []
    for rec in records:
        row = conn.execute(
            """
            SELECT sp.*, c.rubro
            FROM sire_purchases sp
            JOIN companies c ON c.company_ruc = sp.company_ruc
            WHERE sp.company_ruc = ?
              AND sp.ruc_proveedor = ?
              AND sp.tipo_cp = ?
              AND sp.serie = ?
              AND sp.numero = ?
            """,
            (
                rec["company_ruc"],
                rec["ruc_proveedor"],
                rec["tipo_cp"],
                rec["serie"],
                rec["numero"],
            ),
        ).fetchone()
        if row is not None:
            fetched_rows.append(dict(row))

    return pd.DataFrame(fetched_rows)

"""API REST FastAPI para Copiloto Contable PE.

Expone endpoints de producción para ingesta, revisión humana (Human-in-the-Loop),
reentrenamiento PCGE y exportación CONCAR:
- ``GET /``: sirve ``src/web/index.html`` mediante ``FileResponse``.
- ``GET /health``: estado del servicio, SQLite y artefactos ML.
- ``GET /companies``: empresas registradas y periodos disponibles en SIRE.
- ``GET /dashboard/{company_ruc}/{periodo}``: métricas de clasificación PCGE,
  conciliación bancaria y alertas tributarias/ML del periodo.
- ``GET /purchases/{company_ruc}/{periodo}``: listado de compras con filtro
  opcional ``?estado=revisar|auto|validado``.
- ``PATCH /purchases/{purchase_id}/validate``: validación contable humana de
  cuenta PCGE y recálculo automático de cuenta destino.
- ``POST /model/retrain``: reentrenamiento de ``PCGEClassifier`` priorizando
  registros ``auto`` / ``validado`` + base histórica y recarga en memoria.
- ``GET /export/concar/{company_ruc}/{periodo}``: descarga directa del Excel
  CONCAR actualizado mediante ``FileResponse``.
- ``GET /alerts/{company_ruc}/{periodo}``: alertas de ``risk_alerts`` del periodo.
- ``POST /process/sire`` y ``POST /process/bank``: ingesta y procesamiento ML.
"""

from __future__ import annotations

from datetime import datetime
import io
import os
from pathlib import Path
import sqlite3
from typing import Any
import zipfile

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.metrics import accuracy_score

from src.core.database import (
    DEFAULT_DB_PATH,
    PROJECT_ROOT,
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
    map_pcge_destino,
)
from src.ml.reconciler.model import (
    DEFAULT_MODEL_PATH as DEFAULT_RECONCILER_PATH,
    BankReconciler,
)

DEFAULT_WEB_INDEX_PATH = PROJECT_ROOT / "src" / "web" / "index.html"
VALID_ESTADO_FILTERS = {"revisar", "auto", "validado"}
CONCAR_XLSX_MEDIA_TYPE = (
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
)

PLACEHOLDER_INDEX_HTML = """<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Copiloto Contable PE</title>
</head>
<body>
  <h1>Copiloto Contable PE</h1>
  <p>Interfaz web placeholder. Consulta <a href="/docs">/docs</a> o <a href="/health">/health</a>.</p>
</body>
</html>
"""

app = FastAPI(
    title="Copiloto Contable PE API",
    description="API modular de clasificación PCGE, revisión humana, conciliación bancaria y auditoría SUNAT.",
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ValidatePurchaseRequest(BaseModel):
    """Payload JSON para validación humana de cuenta contable PCGE."""

    cuenta_gasto: str = Field(..., min_length=2, max_length=20)


def _resolve_db_path() -> Path:
    state_path = getattr(app.state, "db_path", None)
    if state_path is not None:
        return Path(state_path)
    env_path = os.getenv("COPILOTO_DB_PATH")
    return Path(env_path) if env_path else DEFAULT_DB_PATH


def _resolve_model_path(attr_name: str, default_path: Path) -> Path:
    state_path = getattr(app.state, attr_name, None)
    return Path(state_path) if state_path is not None else default_path


def _resolve_exports_dir() -> Path:
    state_dir = getattr(app.state, "exports_dir", None)
    return Path(state_dir) if state_dir is not None else DEFAULT_EXPORTS_DIR


def _resolve_web_index_path() -> Path:
    state_path = getattr(app.state, "web_index_path", None)
    return Path(state_path) if state_path is not None else DEFAULT_WEB_INDEX_PATH


def _ensure_initialized_db(db_path: Path) -> None:
    if not db_path.exists():
        init_db(db_path, reset=False)
        return
    with connection_scope(db_path) as conn:
        ensure_sire_prediction_columns(conn)
        ensure_pos_sales_table(conn)


def _get_classifier_cache() -> dict[str, PCGEClassifier]:
    cache = getattr(app.state, "classifier_cache", None)
    if cache is None:
        cache = {}
        app.state.classifier_cache = cache
    return cache


def _load_or_train_classifier(
    conn: sqlite3.Connection,
    model_path: Path,
    *,
    force_reload: bool = False,
) -> PCGEClassifier:
    cache = _get_classifier_cache()
    cache_key = str(model_path.resolve())
    if not force_reload and cache_key in cache:
        return cache[cache_key]

    if model_path.exists():
        clf = PCGEClassifier.load(model_path)
        cache[cache_key] = clf
        return clf

    train_df = pd.read_sql(
        """
        SELECT sp.*, c.rubro
        FROM sire_purchases sp
        JOIN companies c ON c.company_ruc = sp.company_ruc
        WHERE sp.cuenta_gasto_final IS NOT NULL
        """,
        conn,
    )
    if train_df.empty:
        raise HTTPException(
            status_code=503,
            detail="No existe pcge_classifier.joblib ni datos etiquetados para entrenarlo.",
        )
    clf = PCGEClassifier()
    clf.train(train_df, target_col="cuenta_gasto_final")
    clf.save(model_path)
    cache[cache_key] = clf
    return clf


def _load_or_train_reconciler(
    conn: sqlite3.Connection,
    model_path: Path,
) -> BankReconciler:
    if model_path.exists():
        return BankReconciler.load(model_path)

    purchases_df = pd.read_sql("SELECT * FROM sire_purchases", conn)
    bank_df = pd.read_sql("SELECT * FROM bank_transactions", conn)
    if purchases_df.empty or bank_df.empty:
        raise HTTPException(
            status_code=503,
            detail="No existe bank_reconciler.joblib ni datos históricos para entrenarlo.",
        )
    rec = BankReconciler()
    rec.train(purchases_df, bank_df)
    rec.save(model_path)
    return rec


def _load_or_train_auditor(
    conn: sqlite3.Connection,
    model_path: Path,
) -> TaxRiskAuditor:
    if model_path.exists():
        return TaxRiskAuditor.load(model_path)

    train_df = pd.read_sql("SELECT * FROM sire_purchases", conn)
    if train_df.empty:
        raise HTTPException(
            status_code=503,
            detail="No existe tax_auditor.joblib ni compras históricas para entrenarlo.",
        )
    auditor = TaxRiskAuditor()
    auditor.train(train_df)
    auditor.save(model_path)
    return auditor


def _extract_xml_bytes(upload: UploadFile, content: bytes) -> list[bytes]:
    name = (upload.filename or "").lower()
    if name.endswith(".zip") or content[:4] == b"PK\x03\x04":
        xmls: list[bytes] = []
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            for member in zf.infolist():
                if not member.is_dir() and member.filename.lower().endswith(".xml"):
                    xmls.append(zf.read(member))
        return xmls
    return [content] if content.strip() else []


def _format_purchase_row(row: sqlite3.Row) -> dict[str, Any]:
    conf = row["confianza"]
    return {
        "id": int(row["id"]),
        "fecha_emision": row["fecha_emision"],
        "tipo_cp": row["tipo_cp"],
        "serie": row["serie"],
        "numero": row["numero"],
        "ruc_proveedor": row["ruc_proveedor"],
        "razon_social_proveedor": row["razon_social_proveedor"],
        "glosa_items": row["glosa_items"],
        "moneda": row["moneda"],
        "base_imponible": round(float(row["base_imponible"] or 0.0), 2),
        "igv": round(float(row["igv"] or 0.0), 2),
        "total_cp": round(float(row["total_cp"] or 0.0), 2),
        "cuenta_gasto_pred": row["cuenta_gasto_pred"],
        "cuenta_destino_pred": row["cuenta_destino_pred"],
        "cuenta_gasto_final": row["cuenta_gasto_final"],
        "confianza": round(float(conf), 6) if conf is not None else None,
        "estado_revision": row["estado_revision"],
        "estado_conciliacion": row["estado_conciliacion"],
    }


def _assert_company_exists(conn: sqlite3.Connection, company_ruc: str) -> sqlite3.Row:
    company = conn.execute(
        "SELECT company_ruc, razon_social, rubro, regimen_tributario FROM companies WHERE company_ruc = ?",
        (company_ruc,),
    ).fetchone()
    if company is None:
        raise HTTPException(
            status_code=404,
            detail=f"No existe empresa registrada con RUC {company_ruc}.",
        )
    return company


# ----------------------------------------------------------------------
# 1. Frontend Web + Salud + Empresas/Periodos
# ----------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def serve_web_index() -> FileResponse:
    """Sirve ``src/web/index.html`` (crea un placeholder mínimo si aún no existe)."""
    index_path = _resolve_web_index_path()
    if not index_path.exists():
        index_path.parent.mkdir(parents=True, exist_ok=True)
        index_path.write_text(PLACEHOLDER_INDEX_HTML, encoding="utf-8")
    return FileResponse(path=index_path, media_type="text/html")


@app.get("/health")
def health() -> dict[str, Any]:
    """Verifica conectividad SQLite y disponibilidad de modelos entrenados."""
    db_path = _resolve_db_path()
    _ensure_initialized_db(db_path)

    clf_path = _resolve_model_path("classifier_model_path", DEFAULT_CLASSIFIER_PATH)
    rec_path = _resolve_model_path("reconciler_model_path", DEFAULT_RECONCILER_PATH)
    aud_path = _resolve_model_path("auditor_model_path", DEFAULT_AUDITOR_PATH)

    with connection_scope(db_path) as conn:
        counts = {
            table: int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
            for table in (
                "companies",
                "sire_purchases",
                "bank_transactions",
                "pos_sales",
                "risk_alerts",
            )
        }

    cache = _get_classifier_cache()
    return {
        "status": "ok",
        "database": str(db_path),
        "counts": counts,
        "models": {
            "pcge_classifier": clf_path.exists(),
            "pcge_classifier_in_memory": str(clf_path.resolve()) in cache,
            "bank_reconciler": rec_path.exists(),
            "tax_auditor": aud_path.exists(),
        },
    }


@app.get("/companies")
def list_companies() -> dict[str, Any]:
    """Devuelve empresas registradas junto con los periodos distintos disponibles."""
    db_path = _resolve_db_path()
    _ensure_initialized_db(db_path)

    with connection_scope(db_path) as conn:
        company_rows = conn.execute(
            """
            SELECT company_ruc, razon_social, rubro
            FROM companies
            ORDER BY company_ruc
            """
        ).fetchall()
        global_periodos = [
            str(r["periodo"])
            for r in conn.execute(
                """
                SELECT DISTINCT periodo
                FROM sire_purchases
                WHERE periodo IS NOT NULL AND TRIM(periodo) != ''
                ORDER BY periodo
                """
            ).fetchall()
        ]
        company_period_rows = conn.execute(
            """
            SELECT DISTINCT company_ruc, periodo
            FROM sire_purchases
            WHERE periodo IS NOT NULL AND TRIM(periodo) != ''
            ORDER BY company_ruc, periodo
            """
        ).fetchall()

    periodos_by_company: dict[str, list[str]] = {}
    for row in company_period_rows:
        periodos_by_company.setdefault(str(row["company_ruc"]), []).append(
            str(row["periodo"])
        )

    companies = [
        {
            "company_ruc": str(r["company_ruc"]),
            "razon_social": str(r["razon_social"]),
            "rubro": str(r["rubro"]),
            "periodos": periodos_by_company.get(str(r["company_ruc"]), []),
        }
        for r in company_rows
    ]

    return {
        "companies": companies,
        "periodos": global_periodos,
    }


# ----------------------------------------------------------------------
# 2. Dashboard, Compras, Validación HITL y Alertas
# ----------------------------------------------------------------------
@app.get("/dashboard/{company_ruc}/{periodo}")
def dashboard(company_ruc: str, periodo: str) -> dict[str, Any]:
    """Devuelve métricas de clasificación, conciliación y riesgo por empresa y periodo."""
    db_path = _resolve_db_path()
    _ensure_initialized_db(db_path)

    with connection_scope(db_path) as conn:
        company = _assert_company_exists(conn, company_ruc)

        sire_rows = conn.execute(
            """
            SELECT id, estado_revision, estado_conciliacion, moneda, total_cp, tipo_cambio
            FROM sire_purchases
            WHERE company_ruc = ? AND periodo = ?
            """,
            (company_ruc, periodo),
        ).fetchall()

        total_compras = len(sire_rows)
        auto_clasificadas = sum(
            1
            for r in sire_rows
            if str(r["estado_revision"] or "").lower() in ("auto", "validado")
        )
        revision_manual = sum(
            1
            for r in sire_rows
            if str(r["estado_revision"] or "").lower() == "revisar"
        )
        sin_clasificar = total_compras - auto_clasificadas - revision_manual

        compras_conciliadas = sum(
            1
            for r in sire_rows
            if str(r["estado_conciliacion"] or "") in ("CONCILIADO_AUTO", "CONCILIADO_POS")
        )
        compras_revision_conc = sum(
            1 for r in sire_rows if str(r["estado_conciliacion"] or "") == "REVISION"
        )
        compras_pendientes_conc = total_compras - compras_conciliadas - compras_revision_conc

        bank_rows = conn.execute(
            """
            SELECT id, tipo_movimiento, estado_conciliacion, monto
            FROM bank_transactions
            WHERE company_ruc = ?
              AND strftime('%Y%m', fecha_operacion) = ?
            """,
            (company_ruc, periodo),
        ).fetchall()

        total_movs = len(bank_rows)
        movs_conciliados = sum(
            1
            for r in bank_rows
            if str(r["estado_conciliacion"] or "") in ("CONCILIADO_AUTO", "CONCILIADO_POS")
        )
        movs_revision = sum(
            1 for r in bank_rows if str(r["estado_conciliacion"] or "") == "REVISION"
        )
        porcentaje_conciliado = (
            round(movs_conciliados / total_movs * 100.0, 2)
            if total_movs > 0
            else (
                round(compras_conciliadas / total_compras * 100.0, 2)
                if total_compras > 0
                else 0.0
            )
        )

        pos_rows = conn.execute(
            """
            SELECT id, estado_conciliacion, monto_bruto
            FROM pos_sales
            WHERE company_ruc = ?
              AND strftime('%Y%m', fecha_venta) = ?
            """,
            (company_ruc, periodo),
        ).fetchall()

        alert_rows = conn.execute(
            """
            SELECT ra.id, ra.sire_purchase_id, ra.alert_type, ra.severity,
                   ra.score, ra.description, ra.status,
                   sp.serie, sp.numero, sp.total_cp, sp.moneda, sp.tipo_cambio
            FROM risk_alerts ra
            JOIN sire_purchases sp ON sp.id = ra.sire_purchase_id
            WHERE ra.company_ruc = ? AND sp.periodo = ?
            ORDER BY
                CASE ra.severity WHEN 'ALTA' THEN 0 WHEN 'MEDIA' THEN 1 ELSE 2 END,
                ra.score DESC
            """,
            (company_ruc, periodo),
        ).fetchall()

    por_severidad = {"ALTA": 0, "MEDIA": 0, "BAJA": 0}
    por_tipo: dict[str, int] = {}
    for a in alert_rows:
        sev = str(a["severity"])
        por_severidad[sev] = por_severidad.get(sev, 0) + 1
        atype = str(a["alert_type"])
        por_tipo[atype] = por_tipo.get(atype, 0) + 1

    return {
        "company": dict(company),
        "periodo": periodo,
        "clasificacion": {
            "total_compras": total_compras,
            "auto_clasificadas": auto_clasificadas,
            "revision_manual": revision_manual,
            "sin_clasificar": sin_clasificar,
        },
        "conciliacion": {
            "movimientos_bancarios": total_movs,
            "movimientos_conciliados": movs_conciliados,
            "movimientos_en_revision": movs_revision,
            "porcentaje_conciliado": porcentaje_conciliado,
            "compras_conciliadas": compras_conciliadas,
            "compras_en_revision": compras_revision_conc,
            "compras_pendientes": compras_pendientes_conc,
            "porcentaje_compras_conciliadas": (
                round(compras_conciliadas / total_compras * 100.0, 2)
                if total_compras > 0
                else 0.0
            ),
            "tickets_pos": len(pos_rows),
            "tickets_pos_conciliados": sum(
                1 for r in pos_rows if r["estado_conciliacion"] == "CONCILIADO_POS"
            ),
        },
        "riesgo": {
            "total_alertas": len(alert_rows),
            "por_severidad": por_severidad,
            "por_tipo": por_tipo,
            "alertas": [
                {
                    "id": int(a["id"]),
                    "sire_purchase_id": int(a["sire_purchase_id"]),
                    "comprobante": f"{a['serie']}-{a['numero']}",
                    "alert_type": a["alert_type"],
                    "severity": a["severity"],
                    "score": round(float(a["score"] or 0.0), 4),
                    "description": a["description"],
                    "status": a["status"],
                }
                for a in alert_rows
            ],
        },
    }


@app.get("/purchases/{company_ruc}/{periodo}")
def list_purchases(
    company_ruc: str,
    periodo: str,
    estado: str | None = Query(
        default=None,
        description="Filtro opcional de estado_revision: revisar, auto o validado.",
    ),
) -> dict[str, Any]:
    """Devuelve las compras del periodo con filtro opcional por ``estado_revision``."""
    estado_norm: str | None = None
    if estado is not None and estado.strip() != "":
        estado_norm = estado.strip().lower()
        if estado_norm not in VALID_ESTADO_FILTERS:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Valor inválido para estado='{estado}'. "
                    f"Usa uno de: {', '.join(sorted(VALID_ESTADO_FILTERS))}."
                ),
            )

    db_path = _resolve_db_path()
    _ensure_initialized_db(db_path)

    with connection_scope(db_path) as conn:
        _assert_company_exists(conn, company_ruc)
        query = """
            SELECT
                id,
                fecha_emision,
                tipo_cp,
                serie,
                numero,
                ruc_proveedor,
                razon_social_proveedor,
                glosa_items,
                moneda,
                base_imponible,
                igv,
                total_cp,
                COALESCE(cuenta_gasto_pred, cuenta_gasto_sugerida) AS cuenta_gasto_pred,
                cuenta_destino_pred,
                cuenta_gasto_final,
                COALESCE(confianza, confianza_modelo) AS confianza,
                estado_revision,
                estado_conciliacion
            FROM sire_purchases
            WHERE company_ruc = ?
              AND periodo = ?
        """
        params: list[Any] = [company_ruc, periodo]
        if estado_norm is not None:
            query += " AND LOWER(COALESCE(estado_revision, '')) = ?"
            params.append(estado_norm)
        query += " ORDER BY fecha_emision, id"

        rows = conn.execute(query, params).fetchall()

    purchases = [_format_purchase_row(r) for r in rows]
    return {
        "company_ruc": company_ruc,
        "periodo": periodo,
        "estado": estado_norm,
        "total": len(purchases),
        "purchases": purchases,
    }


@app.patch("/purchases/{purchase_id}/validate")
def validate_purchase(
    purchase_id: int,
    payload: ValidatePurchaseRequest,
) -> dict[str, Any]:
    """Valida manualmente la cuenta PCGE de una compra y recalcula su cuenta destino."""
    cuenta_gasto = payload.cuenta_gasto.strip()
    if not cuenta_gasto:
        raise HTTPException(
            status_code=400, detail="El campo cuenta_gasto no puede estar vacío."
        )

    destino = map_pcge_destino(cuenta_gasto)
    db_path = _resolve_db_path()
    _ensure_initialized_db(db_path)

    with connection_scope(db_path) as conn:
        exists = conn.execute(
            "SELECT id FROM sire_purchases WHERE id = ?",
            (purchase_id,),
        ).fetchone()
        if exists is None:
            raise HTTPException(
                status_code=404,
                detail=f"No existe compra SIRE con id={purchase_id}.",
            )

        conn.execute(
            """
            UPDATE sire_purchases
            SET cuenta_gasto_final = ?,
                cuenta_gasto_pred = ?,
                cuenta_gasto_sugerida = ?,
                cuenta_destino_pred = ?,
                estado_revision = 'validado'
            WHERE id = ?
            """,
            (
                cuenta_gasto,
                cuenta_gasto,
                cuenta_gasto,
                destino.cuenta_destino,
                purchase_id,
            ),
        )

        updated = conn.execute(
            """
            SELECT
                id,
                company_ruc,
                periodo,
                fecha_emision,
                tipo_cp,
                serie,
                numero,
                ruc_proveedor,
                razon_social_proveedor,
                glosa_items,
                moneda,
                base_imponible,
                igv,
                total_cp,
                COALESCE(cuenta_gasto_pred, cuenta_gasto_sugerida) AS cuenta_gasto_pred,
                cuenta_destino_pred,
                cuenta_gasto_final,
                COALESCE(confianza, confianza_modelo) AS confianza,
                estado_revision,
                estado_conciliacion
            FROM sire_purchases
            WHERE id = ?
            """,
            (purchase_id,),
        ).fetchone()

    assert updated is not None
    result = _format_purchase_row(updated)
    result["company_ruc"] = str(updated["company_ruc"])
    result["periodo"] = str(updated["periodo"])
    result["cuenta_contrapartida_destino"] = destino.cuenta_contrapartida
    return result


@app.get("/alerts/{company_ruc}/{periodo}")
def list_alerts(company_ruc: str, periodo: str) -> dict[str, Any]:
    """Devuelve las alertas de ``risk_alerts`` para la empresa y periodo indicados."""
    db_path = _resolve_db_path()
    _ensure_initialized_db(db_path)

    with connection_scope(db_path) as conn:
        _assert_company_exists(conn, company_ruc)
        rows = conn.execute(
            """
            SELECT
                ra.id,
                ra.company_ruc,
                ra.sire_purchase_id,
                ra.bank_transaction_id,
                ra.alert_type,
                ra.severity,
                ra.score,
                ra.description,
                ra.status,
                ra.created_at,
                sp.periodo,
                sp.fecha_emision,
                sp.tipo_cp,
                sp.serie,
                sp.numero,
                sp.ruc_proveedor,
                sp.razon_social_proveedor,
                sp.moneda,
                sp.total_cp
            FROM risk_alerts ra
            JOIN sire_purchases sp ON sp.id = ra.sire_purchase_id
            WHERE ra.company_ruc = ?
              AND sp.periodo = ?
            ORDER BY
                CASE ra.severity WHEN 'ALTA' THEN 0 WHEN 'MEDIA' THEN 1 ELSE 2 END,
                ra.score DESC,
                ra.id
            """,
            (company_ruc, periodo),
        ).fetchall()

    por_severidad = {"ALTA": 0, "MEDIA": 0, "BAJA": 0}
    por_tipo: dict[str, int] = {}
    alertas: list[dict[str, Any]] = []
    for r in rows:
        sev = str(r["severity"])
        atype = str(r["alert_type"])
        por_severidad[sev] = por_severidad.get(sev, 0) + 1
        por_tipo[atype] = por_tipo.get(atype, 0) + 1
        alertas.append(
            {
                "id": int(r["id"]),
                "company_ruc": str(r["company_ruc"]),
                "sire_purchase_id": int(r["sire_purchase_id"]),
                "bank_transaction_id": (
                    int(r["bank_transaction_id"])
                    if r["bank_transaction_id"] is not None
                    else None
                ),
                "periodo": str(r["periodo"]),
                "fecha_emision": str(r["fecha_emision"]),
                "comprobante": f"{r['serie']}-{r['numero']}",
                "ruc_proveedor": str(r["ruc_proveedor"]),
                "razon_social_proveedor": str(r["razon_social_proveedor"]),
                "moneda": str(r["moneda"]),
                "total_cp": round(float(r["total_cp"] or 0.0), 2),
                "alert_type": atype,
                "severity": sev,
                "score": round(float(r["score"] or 0.0), 4),
                "description": str(r["description"]),
                "status": str(r["status"]),
                "created_at": str(r["created_at"]),
            }
        )

    return {
        "company_ruc": company_ruc,
        "periodo": periodo,
        "total_alertas": len(alertas),
        "por_severidad": por_severidad,
        "por_tipo": por_tipo,
        "alertas": alertas,
    }


# ----------------------------------------------------------------------
# 3. Reentrenamiento PCGE y Descarga directa CONCAR
# ----------------------------------------------------------------------
@app.post("/model/retrain")
def retrain_classifier() -> dict[str, Any]:
    """Reentrena PCGEClassifier con validados, auto y base histórica, y recarga en memoria."""
    db_path = _resolve_db_path()
    _ensure_initialized_db(db_path)
    clf_path = _resolve_model_path("classifier_model_path", DEFAULT_CLASSIFIER_PATH)

    with connection_scope(db_path) as conn:
        df = pd.read_sql(
            """
            SELECT
                sp.*,
                c.rubro
            FROM sire_purchases sp
            JOIN companies c ON c.company_ruc = sp.company_ruc
            WHERE LOWER(COALESCE(sp.estado_revision, '')) IN ('validado', 'auto')
               OR (sp.estado_revision IS NULL AND sp.cuenta_gasto_final IS NOT NULL)
            ORDER BY
                CASE LOWER(COALESCE(sp.estado_revision, ''))
                    WHEN 'validado' THEN 0
                    WHEN 'auto' THEN 1
                    ELSE 2
                END,
                sp.fecha_emision,
                sp.id
            """,
            conn,
        )

    if df.empty:
        raise HTTPException(
            status_code=400,
            detail="No hay compras etiquetadas/validadas suficientes para reentrenar PCGEClassifier.",
        )

    estado_lower = df["estado_revision"].fillna("").astype(str).str.lower()
    cuenta_pred_fallback = df["cuenta_gasto_pred"].fillna(df["cuenta_gasto_sugerida"])

    # Prioridad de etiqueta: validado -> cuenta_gasto_final; auto -> final o pred; histórico -> final
    df["target_cuenta"] = df["cuenta_gasto_final"].where(
        df["cuenta_gasto_final"].notna() & (df["cuenta_gasto_final"].astype(str).str.strip() != ""),
        cuenta_pred_fallback,
    )
    # Para registros 'validado', forzamos siempre cuenta_gasto_final
    mask_val = estado_lower == "validado"
    df.loc[mask_val, "target_cuenta"] = df.loc[mask_val, "cuenta_gasto_final"]

    train_df = df[
        df["target_cuenta"].notna()
        & (df["target_cuenta"].astype(str).str.strip() != "")
    ].copy()
    if train_df.empty or train_df["target_cuenta"].astype(str).nunique() < 2:
        raise HTTPException(
            status_code=400,
            detail="Se requieren al menos 2 cuentas PCGE distintas para entrenar el clasificador.",
        )

    classifier = PCGEClassifier()
    classifier.train(train_df, target_col="target_cuenta")
    saved_path = classifier.save(clf_path)

    # Recarga explícita desde disco en la caché en memoria de la API
    reloaded = PCGEClassifier.load(saved_path)
    cache = _get_classifier_cache()
    cache[str(saved_path.resolve())] = reloaded

    preds_train = reloaded.predict_with_confidence(train_df)
    acc_train = float(
        accuracy_score(
            train_df["target_cuenta"].astype(str),
            preds_train["cuenta_gasto_pred"].astype(str),
        )
    )
    updated_at = datetime.now().isoformat(timespec="seconds")

    train_estados = train_df["estado_revision"].fillna("").astype(str).str.lower()
    return {
        "status": "ok",
        "total_entrenados": int(len(train_df)),
        "accuracy_train": round(acc_train, 6),
        "fecha_actualizacion": updated_at,
        "model_path": str(saved_path),
        "desglose": {
            "validados": int((train_estados == "validado").sum()),
            "auto": int((train_estados == "auto").sum()),
            "base_historica": int((train_estados == "").sum()),
        },
    }


@app.get("/export/concar/{company_ruc}/{periodo}")
def download_concar_export(company_ruc: str, periodo: str) -> FileResponse:
    """Genera al vuelo el Excel CONCAR actualizado ('auto' + 'validado') y lo descarga."""
    db_path = _resolve_db_path()
    _ensure_initialized_db(db_path)

    with connection_scope(db_path) as conn:
        _assert_company_exists(conn, company_ruc)

    exports_dir = _resolve_exports_dir()
    out_file = exports_dir / f"concar_compras_{company_ruc}_{periodo}.xlsx"
    summary = export_concar_compras(
        company_ruc=company_ruc,
        periodo=periodo,
        db_path=db_path,
        output_path=out_file,
    )
    excel_path = Path(summary["excel_path"])
    return FileResponse(
        path=excel_path,
        media_type=CONCAR_XLSX_MEDIA_TYPE,
        filename=excel_path.name,
    )


# ----------------------------------------------------------------------
# 4. Ingesta y procesamiento SIRE / Extracto Bancario
# ----------------------------------------------------------------------
@app.post("/process/sire")
async def process_sire(
    sire_file: UploadFile = File(...),
    xml_files: list[UploadFile] = File(default=[]),
    company_ruc: str | None = Form(default=None),
    periodo: str | None = Form(default=None),
    threshold: float = Form(default=0.85),
    export_concar: bool = Form(default=True),
) -> dict[str, Any]:
    """Ingiere SIRE (.txt/.zip) + XML UBL 2.1, clasifica, audita y exporta CONCAR."""
    db_path = _resolve_db_path()
    _ensure_initialized_db(db_path)

    sire_bytes = await sire_file.read()
    if not sire_bytes:
        raise HTTPException(status_code=400, detail="El archivo SIRE está vacío.")

    try:
        sire_df = parse_sire_rce(
            sire_bytes,
            filename=sire_file.filename,
            default_company_ruc=company_ruc,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Error al parsear archivo SIRE: {exc}",
        ) from exc

    if sire_df.empty:
        raise HTTPException(
            status_code=400,
            detail="El archivo SIRE no contiene registros válidos.",
        )

    xml_bytes_list: list[bytes] = []
    for xml_up in xml_files:
        raw_xml = await xml_up.read()
        xml_bytes_list.extend(_extract_xml_bytes(xml_up, raw_xml))

    xml_stats = {"xml_parsed": 0, "xml_matched": 0}
    if xml_bytes_list:
        sire_df, xml_stats = enrich_sire_with_xmls(sire_df, xml_bytes_list)

    clf_path = _resolve_model_path("classifier_model_path", DEFAULT_CLASSIFIER_PATH)
    aud_path = _resolve_model_path("auditor_model_path", DEFAULT_AUDITOR_PATH)

    with connection_scope(db_path) as conn:
        ingested_df = upsert_sire_purchases(conn, sire_df)
        classifier = _load_or_train_classifier(conn, clf_path)
        preds = classifier.predict_with_confidence(ingested_df, threshold=threshold)

        update_records = [
            (
                str(row.cuenta_gasto_pred),
                str(row.cuenta_gasto_pred),
                str(row.cuenta_destino_pred),
                float(row.confianza),
                float(row.confianza),
                str(row.estado_revision),
                int(purchase_id),
            )
            for purchase_id, row in zip(ingested_df["id"], preds.itertuples(index=False))
        ]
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
            update_records,
        )

        # Audita compras de las empresas afectadas (para duplicados y contexto completo)
        auditor = _load_or_train_auditor(conn, aud_path)
        affected_rucs = sorted(set(ingested_df["company_ruc"].astype(str)))
        placeholders = ",".join("?" for _ in affected_rucs)
        company_purchases = pd.read_sql(
            f"SELECT * FROM sire_purchases WHERE company_ruc IN ({placeholders})",
            conn,
            params=affected_rucs,
        )
        company_bank = pd.read_sql(
            f"SELECT * FROM bank_transactions WHERE company_ruc IN ({placeholders})",
            conn,
            params=affected_rucs,
        )
        _, all_alerts = auditor.generate_alerts(
            company_purchases, bank_df=company_bank
        )

        ingested_ids = [int(pid) for pid in ingested_df["id"]]
        batch_alerts = (
            all_alerts[all_alerts["sire_purchase_id"].isin(ingested_ids)].copy()
            if not all_alerts.empty
            else all_alerts
        )

        id_placeholders = ",".join("?" for _ in ingested_ids)
        conn.execute(
            f"DELETE FROM risk_alerts WHERE sire_purchase_id IN ({id_placeholders})",
            ingested_ids,
        )
        if not batch_alerts.empty:
            alert_records = [
                (
                    str(r.company_ruc),
                    int(r.sire_purchase_id),
                    int(r.bank_transaction_id)
                    if pd.notna(r.bank_transaction_id)
                    else None,
                    str(r.alert_type),
                    str(r.severity),
                    float(r.score),
                    str(r.description),
                    str(r.status),
                )
                for r in batch_alerts.itertuples(index=False)
            ]
            conn.executemany(
                """
                INSERT INTO risk_alerts (
                    company_ruc, sire_purchase_id, bank_transaction_id,
                    alert_type, severity, score, description, status
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                alert_records,
            )

    target_ruc = company_ruc or str(ingested_df["company_ruc"].iloc[0])
    target_periodo = periodo or str(ingested_df["periodo"].iloc[0])

    concar_summary: dict[str, Any] | None = None
    concar_excel_path: str | None = None
    if export_concar:
        exports_dir = _resolve_exports_dir()
        out_file = exports_dir / f"concar_compras_{target_ruc}_{target_periodo}.xlsx"
        raw_summary = export_concar_compras(
            company_ruc=target_ruc,
            periodo=target_periodo,
            db_path=db_path,
            output_path=out_file,
        )
        concar_excel_path = str(raw_summary["excel_path"])
        concar_summary = {
            **raw_summary,
            "excel_path": concar_excel_path,
        }

    auto_cnt = int((preds["estado_revision"] == "auto").sum())
    rev_cnt = int((preds["estado_revision"] == "revisar").sum())
    sev_counts = (
        batch_alerts["severity"].value_counts().to_dict()
        if not batch_alerts.empty
        else {}
    )

    return {
        "company_ruc": target_ruc,
        "periodo": target_periodo,
        "registros_leidos": len(sire_df),
        "registros_procesados": len(ingested_df),
        "xml_enriquecidos": xml_stats["xml_matched"],
        "xml_recibidos": xml_stats["xml_parsed"],
        "clasificacion": {
            "auto_aprobadas": auto_cnt,
            "revision_manual": rev_cnt,
            "detalle": [
                {
                    "sire_purchase_id": int(pid),
                    "comprobante": f"{row_in.serie}-{row_in.numero}",
                    "cuenta_gasto_pred": str(row_pred.cuenta_gasto_pred),
                    "cuenta_destino_pred": str(row_pred.cuenta_destino_pred),
                    "confianza": round(float(row_pred.confianza), 4),
                    "estado_revision": str(row_pred.estado_revision),
                }
                for row_in, pid, row_pred in zip(
                    ingested_df.itertuples(index=False),
                    ingested_df["id"],
                    preds.itertuples(index=False),
                )
            ],
        },
        "auditoria": {
            "total_alertas": len(batch_alerts),
            "por_severidad": sev_counts,
            "alertas": [
                {
                    "sire_purchase_id": int(r.sire_purchase_id),
                    "comprobante": str(r.comprobante),
                    "alert_type": str(r.alert_type),
                    "severity": str(r.severity),
                    "score": round(float(r.score), 4),
                    "description": str(r.description),
                }
                for r in batch_alerts.itertuples(index=False)
            ],
        },
        "concar_excel_path": concar_excel_path,
        "concar_summary": concar_summary,
    }


@app.post("/process/bank")
async def process_bank(
    bank_file: UploadFile = File(...),
    company_ruc: str | None = Form(default=None),
    banco: str | None = Form(default=None),
    numero_cuenta: str | None = Form(default=None),
    moneda: str | None = Form(default=None),
) -> dict[str, Any]:
    """Ingiere extracto bancario CSV/Excel y ejecuta BankReconciler (Motor A + Motor B)."""
    db_path = _resolve_db_path()
    _ensure_initialized_db(db_path)

    raw_bytes = await bank_file.read()
    if not raw_bytes:
        raise HTTPException(
            status_code=400, detail="El extracto bancario está vacío."
        )

    try:
        bank_df = parse_bank_statement(
            raw_bytes,
            filename=bank_file.filename,
            company_ruc=company_ruc,
            banco=banco,
            numero_cuenta=numero_cuenta,
            moneda=moneda,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Error al normalizar el extracto bancario: {exc}",
        ) from exc

    if bank_df.empty:
        raise HTTPException(
            status_code=400,
            detail="El extracto bancario no contiene movimientos válidos.",
        )

    rec_path = _resolve_model_path("reconciler_model_path", DEFAULT_RECONCILER_PATH)

    with connection_scope(db_path) as conn:
        ingested_bank_df, inserted_new = insert_bank_transactions(conn, bank_df)
        reconciler = _load_or_train_reconciler(conn, rec_path)

        affected_rucs = sorted(set(ingested_bank_df["company_ruc"].astype(str)))
        placeholders = ",".join("?" for _ in affected_rucs)

        # Compras elegibles para cruce (pendientes o aún no confirmadas)
        candidate_purchases = pd.read_sql(
            f"""
            SELECT *
            FROM sire_purchases
            WHERE company_ruc IN ({placeholders})
              AND estado_conciliacion IN ('PENDIENTE', 'REVISION')
            """,
            conn,
            params=affected_rucs,
        )
        pending_pos = pd.read_sql(
            f"""
            SELECT *
            FROM pos_sales
            WHERE company_ruc IN ({placeholders})
              AND estado_conciliacion = 'PENDIENTE'
            """,
            conn,
            params=affected_rucs,
        )

        # Solo conciliamos movimientos del lote que estén pendientes/en revisión
        target_bank = ingested_bank_df[
            ingested_bank_df["estado_conciliacion"].isin(["PENDIENTE", "REVISION"])
        ].copy()

        recon = reconciler.reconcile(
            candidate_purchases, target_bank, pending_pos
        )
        cargos_df = recon["cargos"]
        pos_batches_df = recon["pos_batches"]

        if not cargos_df.empty:
            conn.executemany(
                """
                UPDATE bank_transactions
                SET sire_purchase_id = ?,
                    estado_conciliacion = ?
                WHERE id = ?
                """,
                [
                    (int(r.id_comp), str(r.estado_conciliacion), int(r.id_bank))
                    for r in cargos_df.itertuples(index=False)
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
                    for r in cargos_df.itertuples(index=False)
                ],
            )

        if not pos_batches_df.empty:
            conn.executemany(
                """
                UPDATE bank_transactions
                SET estado_conciliacion = 'CONCILIADO_POS'
                WHERE id = ?
                """,
                [(int(r.id_bank),) for r in pos_batches_df.itertuples(index=False)],
            )
            ticket_updates: list[tuple[int, int]] = []
            for r in pos_batches_df.itertuples(index=False):
                bid = int(r.id_bank)
                for tid in r.ticket_ids:
                    ticket_updates.append((bid, int(tid)))
            if ticket_updates:
                conn.executemany(
                    """
                    UPDATE pos_sales
                    SET estado_conciliacion = 'CONCILIADO_POS',
                        bank_transaction_id = ?
                    WHERE id = ?
                    """,
                    ticket_updates,
                )

    auto_df = (
        cargos_df[cargos_df["estado_conciliacion"] == "CONCILIADO_AUTO"]
        if not cargos_df.empty
        else cargos_df
    )
    rev_df = (
        cargos_df[cargos_df["estado_conciliacion"] == "REVISION"]
        if not cargos_df.empty
        else cargos_df
    )

    matched_bank_ids = set()
    if not cargos_df.empty:
        matched_bank_ids.update(int(x) for x in cargos_df["id_bank"])
    if not pos_batches_df.empty:
        matched_bank_ids.update(int(x) for x in pos_batches_df["id_bank"])

    return {
        "company_rucs": sorted(set(ingested_bank_df["company_ruc"].astype(str))),
        "bancos": sorted(set(ingested_bank_df["banco"].astype(str))),
        "movimientos_leidos": len(bank_df),
        "movimientos_nuevos": inserted_new,
        "conciliados_auto": len(auto_df),
        "revision_manual": len(rev_df),
        "conciliados_pos": len(pos_batches_df),
        "pendientes": int(
            sum(
                1
                for bid in ingested_bank_df["id"]
                if int(bid) not in matched_bank_ids
            )
        ),
        "partidas_conciliadas_1a1": (
            auto_df[
                [
                    "id_bank",
                    "id_comp",
                    "fecha_operacion",
                    "numero_operacion",
                    "monto",
                    "cp_key",
                    "razon_social_proveedor",
                    "total_cp",
                    "tipo_cruce",
                    "probabilidad",
                    "estado_conciliacion",
                ]
            ].to_dict(orient="records")
            if not auto_df.empty
            else []
        ),
        "partidas_revision": (
            rev_df[
                [
                    "id_bank",
                    "id_comp",
                    "fecha_operacion",
                    "numero_operacion",
                    "monto",
                    "cp_key",
                    "razon_social_proveedor",
                    "total_cp",
                    "tipo_cruce",
                    "probabilidad",
                    "estado_conciliacion",
                ]
            ].to_dict(orient="records")
            if not rev_df.empty
            else []
        ),
        "lotes_yape_pos": (
            pos_batches_df[
                [
                    "id_bank",
                    "canal",
                    "fecha_operacion",
                    "numero_operacion",
                    "cantidad_tickets",
                    "suma_bruta_pos",
                    "comision_soles",
                    "monto_abono",
                    "estado_conciliacion",
                ]
            ].to_dict(orient="records")
            if not pos_batches_df.empty
            else []
        ),
    }

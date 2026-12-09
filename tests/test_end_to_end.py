"""Pruebas end-to-end para CONCAR, flujo Human-in-the-Loop (FastAPI) y TaxRiskAuditor."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient
from openpyxl import load_workbook
import pandas as pd
import pytest

from src.api.main import app
from src.core.database import connection_scope, init_db, upsert_company
from src.export.concar_export import export_concar_compras
from src.ml.auditor.model import (
    ALERT_TYPE_BANCARIZACION,
    ALERT_TYPE_DUPLICADO,
    TaxRiskAuditor,
)


def _insert_purchase(
    conn,
    *,
    company_ruc: str = "20603378459",
    periodo: str = "202612",
    fecha_emision: str = "2026-12-10",
    tipo_cp: str = "01",
    serie: str = "F001",
    numero: str = "00000001",
    ruc_proveedor: str = "20100055237",
    razon_social_proveedor: str = "ALICORP S.A.A.",
    moneda: str = "PEN",
    tipo_cambio: float = 1.0,
    base_imponible: float = 100.0,
    igv: float = 18.0,
    otros_tributos: float = 0.0,
    total_cp: float = 118.0,
    glosa_items: str = "Aceite vegetal comestible",
    medio_pago: str = "003",
    bancarizado: int = 1,
    cuenta_gasto_pred: str | None = "6021",
    cuenta_destino_pred: str | None = "24111",
    confianza: float | None = 0.92,
    estado_revision: str | None = "auto",
    cuenta_gasto_final: str | None = None,
) -> int:
    cur = conn.execute(
        """
        INSERT INTO sire_purchases (
            company_ruc, periodo, fecha_emision, tipo_cp, serie, numero,
            ruc_proveedor, razon_social_proveedor, moneda, tipo_cambio,
            base_imponible, igv, otros_tributos, total_cp, glosa_items,
            medio_pago, bancarizado, cuenta_gasto_sugerida, cuenta_gasto_pred,
            cuenta_destino_pred, confianza_modelo, confianza, estado_revision,
            cuenta_gasto_final
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            company_ruc,
            periodo,
            fecha_emision,
            tipo_cp,
            serie,
            numero,
            ruc_proveedor,
            razon_social_proveedor,
            moneda,
            tipo_cambio,
            base_imponible,
            igv,
            otros_tributos,
            total_cp,
            glosa_items,
            medio_pago,
            bancarizado,
            cuenta_gasto_pred,
            cuenta_gasto_pred,
            cuenta_destino_pred,
            confianza,
            confianza,
            estado_revision,
            cuenta_gasto_final,
        ),
    )
    return int(cur.lastrowid)


@pytest.fixture()
def isolated_db(tmp_path: Path):
    db_path = tmp_path / "copiloto_test.db"
    init_db(db_path, reset=True)
    with connection_scope(db_path) as conn:
        upsert_company(
            conn,
            company_ruc="20603378459",
            razon_social="SABORES DEL PERU GASTRONOMIA S.A.C.",
            rubro="RESTAURANTE",
        )
    return db_path


def test_concar_export_strict_double_entry_balance(isolated_db: Path, tmp_path: Path) -> None:
    """Valida que sum(Debe) == sum(Haber) en PEN, USD y por cada asiento en CONCAR."""
    with connection_scope(isolated_db) as conn:
        # Factura PEN auto
        _insert_purchase(
            conn,
            tipo_cp="01",
            serie="F001",
            numero="000101",
            base_imponible=1000.00,
            igv=180.00,
            total_cp=1180.00,
            cuenta_gasto_pred="6021",
            estado_revision="auto",
        )
        # Factura USD validada manualmente
        _insert_purchase(
            conn,
            tipo_cp="01",
            serie="F002",
            numero="000102",
            moneda="USD",
            tipo_cambio=3.745,
            base_imponible=200.00,
            igv=36.00,
            total_cp=236.00,
            cuenta_gasto_pred="6371",
            cuenta_gasto_final="6371",
            cuenta_destino_pred="951",
            estado_revision="validado",
        )
        # Nota de Crédito PEN (signo negativo, invertida en CONCAR)
        _insert_purchase(
            conn,
            tipo_cp="07",
            serie="FC01",
            numero="000015",
            base_imponible=-150.00,
            igv=-27.00,
            total_cp=-177.00,
            cuenta_gasto_pred="6021",
            estado_revision="auto",
        )
        # Nota de Débito PEN
        _insert_purchase(
            conn,
            tipo_cp="08",
            serie="FD01",
            numero="000004",
            base_imponible=50.00,
            igv=9.00,
            total_cp=59.00,
            cuenta_gasto_pred="6021",
            estado_revision="auto",
        )
        # Factura en revisión manual (no debe ir a ASIENTOS_CONCAR)
        _insert_purchase(
            conn,
            tipo_cp="01",
            serie="F003",
            numero="000103",
            base_imponible=300.00,
            igv=54.00,
            total_cp=354.00,
            cuenta_gasto_pred="6561",
            confianza=0.52,
            estado_revision="revisar",
        )

    out_xlsx = tmp_path / "concar_test.xlsx"
    summary = export_concar_compras(
        company_ruc="20603378459",
        periodo="202612",
        db_path=isolated_db,
        output_path=out_xlsx,
    )

    assert summary["asientos_generados"] == 4
    assert summary["asientos_cuadrados"] == 4
    assert summary["revision_manual"] == 1
    assert summary["total_debe_pen"] == pytest.approx(summary["total_haber_pen"], abs=0.01)
    assert summary["total_debe_usd"] == pytest.approx(summary["total_haber_usd"], abs=0.01)

    wb = load_workbook(out_xlsx)
    assert wb.sheetnames == ["ASIENTOS_CONCAR", "REVISION_MANUAL"]
    ws = wb["ASIENTOS_CONCAR"]
    headers = [ws.cell(1, c).value for c in range(1, ws.max_column + 1)]
    idx = {name: i + 1 for i, name in enumerate(headers)}

    total_debe_pen = 0.0
    total_haber_pen = 0.0
    total_debe_usd = 0.0
    total_haber_usd = 0.0
    by_voucher: dict[str, list[float]] = {}

    for row in range(2, ws.max_row + 1):
        comp = str(ws.cell(row, idx["Comprobante"]).value)
        dp = float(ws.cell(row, idx["Debe_PEN"]).value or 0.0)
        hp = float(ws.cell(row, idx["Haber_PEN"]).value or 0.0)
        du = float(ws.cell(row, idx["Debe_USD"]).value or 0.0)
        hu = float(ws.cell(row, idx["Haber_USD"]).value or 0.0)
        total_debe_pen += dp
        total_haber_pen += hp
        total_debe_usd += du
        total_haber_usd += hu
        acc = by_voucher.setdefault(comp, [0.0, 0.0, 0.0, 0.0])
        acc[0] += dp
        acc[1] += hp
        acc[2] += du
        acc[3] += hu

    assert total_debe_pen == pytest.approx(total_haber_pen, abs=0.01)
    assert total_debe_usd == pytest.approx(total_haber_usd, abs=0.01)
    for comp, (dp, hp, du, hu) in by_voucher.items():
        assert dp == pytest.approx(hp, abs=0.01), f"Descuadre PEN en {comp}"
        assert du == pytest.approx(hu, abs=0.01), f"Descuadre USD en {comp}"


def test_hitl_fastapi_workflow(isolated_db: Path, tmp_path: Path) -> None:
    """Valida /companies -> /purchases -> PATCH /validate -> /export/concar con TestClient."""
    with connection_scope(isolated_db) as conn:
        _insert_purchase(
            conn,
            serie="F001",
            numero="000201",
            base_imponible=500.00,
            igv=90.00,
            total_cp=590.00,
            cuenta_gasto_pred="6021",
            cuenta_destino_pred="24111",
            confianza=0.94,
            estado_revision="auto",
        )
        review_id = _insert_purchase(
            conn,
            serie="F002",
            numero="000202",
            ruc_proveedor="20389230724",
            razon_social_proveedor="SODIMAC PERU S.A.",
            base_imponible=250.00,
            igv=45.00,
            total_cp=295.00,
            glosa_items="Focos LED y candados de seguridad",
            cuenta_gasto_pred="6343",
            cuenta_destino_pred="941",
            confianza=0.51,
            estado_revision="revisar",
        )

    app.state.db_path = isolated_db
    app.state.exports_dir = tmp_path / "exports"
    try:
        client = TestClient(app)

        # 1. GET /companies
        r_comp = client.get("/companies")
        assert r_comp.status_code == 200
        comp_payload = r_comp.json()
        assert any(c["company_ruc"] == "20603378459" for c in comp_payload["companies"])
        assert "202612" in comp_payload["periodos"]

        # 2. GET /purchases/{ruc}/{periodo}?estado=revisar
        r_rev = client.get("/purchases/20603378459/202612?estado=revisar")
        assert r_rev.status_code == 200
        rev_items = r_rev.json()["purchases"]
        assert len(rev_items) == 1
        assert rev_items[0]["id"] == review_id
        assert rev_items[0]["estado_revision"] == "revisar"

        # 3. PATCH /purchases/{id}/validate
        r_val = client.patch(
            f"/purchases/{review_id}/validate",
            json={"cuenta_gasto": "6561"},
        )
        assert r_val.status_code == 200
        val_json = r_val.json()
        assert val_json["id"] == review_id
        assert val_json["cuenta_gasto_final"] == "6561"
        assert val_json["cuenta_gasto_pred"] == "6561"
        assert val_json["cuenta_destino_pred"] == "941"
        assert val_json["estado_revision"] == "validado"

        # Verificar que desaparece de ?estado=revisar y aparece en ?estado=validado
        assert client.get("/purchases/20603378459/202612?estado=revisar").json()["total"] == 0
        assert client.get("/purchases/20603378459/202612?estado=validado").json()["total"] == 1

        # 4. GET /export/concar/{ruc}/{periodo}
        r_exp = client.get("/export/concar/20603378459/202612")
        assert r_exp.status_code == 200
        assert "spreadsheetml" in r_exp.headers["content-type"]

        wb = load_workbook(io.BytesIO(r_exp.content))
        ws_concar = wb["ASIENTOS_CONCAR"]
        ws_rev = wb["REVISION_MANUAL"]
        assert ws_rev.max_row == 1  # sin pendientes tras la validación

        headers = [ws_concar.cell(1, c).value for c in range(1, ws_concar.max_column + 1)]
        idx = {name: i + 1 for i, name in enumerate(headers)}
        accounts_in_concar = {
            str(ws_concar.cell(r, idx["Cuenta"]).value)
            for r in range(2, ws_concar.max_row + 1)
        }
        assert {"6021", "6561"}.issubset(accounts_in_concar)

        sum_debe = sum(
            float(ws_concar.cell(r, idx["Debe_PEN"]).value or 0.0)
            for r in range(2, ws_concar.max_row + 1)
        )
        sum_haber = sum(
            float(ws_concar.cell(r, idx["Haber_PEN"]).value or 0.0)
            for r in range(2, ws_concar.max_row + 1)
        )
        assert sum_debe == pytest.approx(sum_haber, abs=0.01)
    finally:
        app.state.db_path = None
        app.state.exports_dir = None


def test_tax_risk_auditor_bancarizacion_and_duplicates() -> None:
    """Valida reglas SUNAT del TaxRiskAuditor: bancarización >= S/ 2,000 y duplicados."""
    train_rows = [
        {
            "id": i,
            "company_ruc": "20603378459",
            "periodo": "202605",
            "fecha_emision": f"2026-05-{(i % 28) + 1:02d}",
            "serie": "F001",
            "numero": f"{i:06d}",
            "ruc_proveedor": "20100055237",
            "razon_social_proveedor": "ALICORP S.A.A.",
            "moneda": "PEN",
            "tipo_cambio": 1.0,
            "total_cp": 450.0 + (i % 5) * 35.0,
            "bancarizado": 1,
            "medio_pago": "003",
            "cuenta_gasto_final": "6021",
            "estado_conciliacion": "CONCILIADO_AUTO",
        }
        for i in range(1, 41)
    ]
    auditor = TaxRiskAuditor()
    auditor.train(pd.DataFrame(train_rows))

    audit_df = pd.DataFrame(
        [
            # 1. Compra normal
            {
                "id": 101,
                "company_ruc": "20603378459",
                "periodo": "202612",
                "fecha_emision": "2026-12-03",
                "serie": "F001",
                "numero": "000501",
                "ruc_proveedor": "20100055237",
                "razon_social_proveedor": "ALICORP S.A.A.",
                "moneda": "PEN",
                "tipo_cambio": 1.0,
                "total_cp": 480.00,
                "bancarizado": 1,
                "medio_pago": "003",
                "cuenta_gasto_final": "6021",
                "estado_conciliacion": "CONCILIADO_AUTO",
            },
            # 2. Infracción Ley 28194: >= S/ 2,000 sin bancarizar (medio_pago 009)
            {
                "id": 102,
                "company_ruc": "20603378459",
                "periodo": "202612",
                "fecha_emision": "2026-12-05",
                "serie": "F001",
                "numero": "000502",
                "ruc_proveedor": "20100055237",
                "razon_social_proveedor": "ALICORP S.A.A.",
                "moneda": "PEN",
                "tipo_cambio": 1.0,
                "total_cp": 2450.00,
                "bancarizado": 0,
                "medio_pago": "009",
                "cuenta_gasto_final": "6021",
                "estado_conciliacion": "PENDIENTE",
            },
            # 3. Original y 4. Duplicado (misma empresa, RUC proveedor, fecha y monto)
            {
                "id": 103,
                "company_ruc": "20603378459",
                "periodo": "202612",
                "fecha_emision": "2026-12-08",
                "serie": "F005",
                "numero": "000801",
                "ruc_proveedor": "20100154308",
                "razon_social_proveedor": "SAN FERNANDO S.A.",
                "moneda": "PEN",
                "tipo_cambio": 1.0,
                "total_cp": 820.00,
                "bancarizado": 1,
                "medio_pago": "003",
                "cuenta_gasto_final": "6021",
                "estado_conciliacion": "CONCILIADO_AUTO",
            },
            {
                "id": 104,
                "company_ruc": "20603378459",
                "periodo": "202612",
                "fecha_emision": "2026-12-08",
                "serie": "F005",
                "numero": "000801-DUP",
                "ruc_proveedor": "20100154308",
                "razon_social_proveedor": "SAN FERNANDO S.A.",
                "moneda": "PEN",
                "tipo_cambio": 1.0,
                "total_cp": 820.00,
                "bancarizado": 1,
                "medio_pago": "003",
                "cuenta_gasto_final": "6021",
                "estado_conciliacion": "PENDIENTE",
            },
        ]
    )

    _, alerts_df = auditor.generate_alerts(audit_df)

    banc_alerts = alerts_df[alerts_df["alert_type"] == ALERT_TYPE_BANCARIZACION]
    assert len(banc_alerts) == 1
    assert int(banc_alerts.iloc[0]["sire_purchase_id"]) == 102
    assert banc_alerts.iloc[0]["severity"] == "ALTA"
    assert "Ley 28194" in banc_alerts.iloc[0]["description"]

    dup_alerts = alerts_df[alerts_df["alert_type"] == ALERT_TYPE_DUPLICADO]
    assert len(dup_alerts) == 1
    assert int(dup_alerts.iloc[0]["sire_purchase_id"]) == 104
    assert dup_alerts.iloc[0]["severity"] == "ALTA"
    assert "duplicado" in dup_alerts.iloc[0]["description"].lower()

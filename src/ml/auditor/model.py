"""Auditor de anomalías y riesgo tributario (Capa 1 SUNAT + Capa 2 IsolationForest + Cruce M2).

Implementa ``TaxRiskAuditor`` combinando:
- **Capa 1 (Reglas SUNAT)**:
  - Bancarización Ley N° 28194: ``total_cp >= 2,000`` (PEN) o ``>= 500`` (USD) con ``bancarizado == 0``.
  - Duplicados: misma ``(company_ruc, ruc_proveedor, fecha_emision, round(total_cp, 2))``.
- **Capa 2 (ML No Supervisado)**:
  - Features contextuales por ``(company_ruc, cuenta_activa)`` y ``(company_ruc, ruc_proveedor)``
    calculadas con medianas e IQR de entrenamiento (``ratio_vs_cuenta``, ``z_robusto_cuenta``,
    ``ratio_vs_prov``, ``log_monto_pen``), escaladas con ``RobustScaler`` y evaluadas con
    ``IsolationForest(n_estimators=200, contamination=0.015, random_state=42)``.
- **Verificación cruzada con Módulo 2**:
  - Comprobantes en Q4 (meses 10-12) con ``total_pen >= 2,000`` marcados como bancarizados
    en SIRE pero sin conciliación bancaria confirmada (``SIN_CRUCE_BANCARIO``, severidad ``BAJA``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.preprocessing import RobustScaler

from src.core.database import PROJECT_ROOT

DEFAULT_MODEL_PATH = PROJECT_ROOT / "data" / "models" / "tax_auditor.joblib"

AUDITOR_FEATURES: list[str] = [
    "ratio_vs_cuenta",
    "z_robusto_cuenta",
    "ratio_vs_prov",
    "log_monto_pen",
]

ALERT_TYPE_BANCARIZACION = "BANCARIZACION_LEY_28194"
ALERT_TYPE_DUPLICADO = "DUPLICADO_COMPROBANTE"
ALERT_TYPE_ML = "ANOMALIA_MONTO_ML"
ALERT_TYPE_SIN_CRUCE = "SIN_CRUCE_BANCARIO"

SEVERITY_ORDER: dict[str, int] = {
    "ALTA": 0,
    "MEDIA": 1,
    "BAJA": 2,
}


class TaxRiskAuditor:
    """Detector híbrido de riesgo tributario SUNAT y anomalías de gasto en SIRE."""

    def __init__(
        self,
        *,
        n_estimators: int = 200,
        contamination: float = 0.015,
        random_state: int = 42,
        high_ratio_threshold: float = 4.0,
        pen_bancarizacion_limit: float = 2000.0,
        usd_bancarizacion_limit: float = 500.0,
        q4_start_date: str = "2026-10-01",
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.contamination = float(contamination)
        self.random_state = int(random_state)
        self.high_ratio_threshold = float(high_ratio_threshold)
        self.pen_bancarizacion_limit = float(pen_bancarizacion_limit)
        self.usd_bancarizacion_limit = float(usd_bancarizacion_limit)
        self.q4_start_date = str(q4_start_date)
        self.feature_names: list[str] = list(AUDITOR_FEATURES)

        self.scaler: RobustScaler | None = None
        self.iso_forest: IsolationForest | None = None
        self.stats_cuenta_: pd.DataFrame | None = None
        self.stats_prov_: pd.DataFrame | None = None
        self.stats_company_: pd.DataFrame | None = None
        self.global_median_: float = 1.0
        self.global_iqr_: float = 1.0

    @staticmethod
    def _prepare_base_frame(df: pd.DataFrame) -> pd.DataFrame:
        work = df.copy()
        work["fecha_emision_dt"] = pd.to_datetime(work["fecha_emision"])
        work["fecha_emision_str"] = work["fecha_emision_dt"].dt.strftime("%Y-%m-%d")
        work["moneda"] = work["moneda"].fillna("PEN").astype(str).str.upper()
        tipo_cambio = pd.to_numeric(work["tipo_cambio"], errors="coerce").fillna(1.0)
        total_cp = pd.to_numeric(work["total_cp"], errors="coerce").fillna(0.0)
        work["total_cp_num"] = total_cp
        work["total_pen"] = np.where(
            work["moneda"] == "PEN",
            total_cp,
            total_cp * tipo_cambio,
        )

        # Usa cuenta predicha por Módulo 1 si existe; si no, cuenta_gasto_final
        if (
            "cuenta_gasto_pred" in work.columns
            and work["cuenta_gasto_pred"].notna().any()
        ):
            cuenta = work["cuenta_gasto_pred"].fillna(work.get("cuenta_gasto_final"))
        elif (
            "cuenta_gasto_sugerida" in work.columns
            and work["cuenta_gasto_sugerida"].notna().any()
        ):
            cuenta = work["cuenta_gasto_sugerida"].fillna(
                work.get("cuenta_gasto_final")
            )
        else:
            cuenta = work.get("cuenta_gasto_final", pd.Series("", index=work.index))
        work["cuenta_activa"] = cuenta.fillna("SIN_CUENTA").astype(str)
        work["ruc_proveedor"] = work["ruc_proveedor"].fillna("").astype(str)
        work["company_ruc"] = work["company_ruc"].fillna("").astype(str)
        return work

    def _fit_contextual_stats(self, base_df: pd.DataFrame) -> None:
        stats_cuenta = (
            base_df.groupby(["company_ruc", "cuenta_activa"])["total_pen"]
            .agg(
                mediana_cuenta="median",
                q75=lambda s: s.quantile(0.75),
                q25=lambda s: s.quantile(0.25),
            )
            .reset_index()
        )
        stats_cuenta["iqr_cuenta"] = (
            (stats_cuenta["q75"] - stats_cuenta["q25"])
            .replace(0.0, np.nan)
            .fillna(stats_cuenta["mediana_cuenta"] * 0.25)
            .replace(0.0, 1.0)
        )
        self.stats_cuenta_ = stats_cuenta[
            ["company_ruc", "cuenta_activa", "mediana_cuenta", "iqr_cuenta"]
        ].copy()

        self.stats_prov_ = (
            base_df.groupby(["company_ruc", "ruc_proveedor"])["total_pen"]
            .agg(mediana_prov="median")
            .reset_index()
        )

        stats_emp = (
            base_df.groupby("company_ruc")["total_pen"]
            .agg(
                mediana_emp="median",
                q75_emp=lambda s: s.quantile(0.75),
                q25_emp=lambda s: s.quantile(0.25),
            )
            .reset_index()
        )
        stats_emp["iqr_emp"] = (
            (stats_emp["q75_emp"] - stats_emp["q25_emp"])
            .replace(0.0, np.nan)
            .fillna(stats_emp["mediana_emp"] * 0.25)
            .replace(0.0, 1.0)
        )
        self.stats_company_ = stats_emp[
            ["company_ruc", "mediana_emp", "iqr_emp"]
        ].copy()

        med = float(base_df["total_pen"].median()) if not base_df.empty else 1.0
        q75 = float(base_df["total_pen"].quantile(0.75)) if not base_df.empty else 1.0
        q25 = float(base_df["total_pen"].quantile(0.25)) if not base_df.empty else 0.0
        self.global_median_ = med if med > 0 else 1.0
        iqr_g = q75 - q25
        self.global_iqr_ = (
            iqr_g if iqr_g > 0 else (self.global_median_ * 0.25 or 1.0)
        )

    def _transform_contextual_features(self, base_df: pd.DataFrame) -> pd.DataFrame:
        if (
            self.stats_cuenta_ is None
            or self.stats_prov_ is None
            or self.stats_company_ is None
        ):
            raise RuntimeError(
                "TaxRiskAuditor no ha sido entrenado ni cargado."
            )

        work = base_df.merge(
            self.stats_cuenta_,
            on=["company_ruc", "cuenta_activa"],
            how="left",
        )
        work = work.merge(
            self.stats_prov_,
            on=["company_ruc", "ruc_proveedor"],
            how="left",
        )
        work = work.merge(
            self.stats_company_,
            on="company_ruc",
            how="left",
        )

        work["mediana_emp"] = work["mediana_emp"].fillna(self.global_median_).replace(0.0, 1.0)
        work["iqr_emp"] = work["iqr_emp"].fillna(self.global_iqr_).replace(0.0, 1.0)
        work["mediana_cuenta"] = (
            work["mediana_cuenta"].fillna(work["mediana_emp"]).replace(0.0, 1.0)
        )
        work["iqr_cuenta"] = (
            work["iqr_cuenta"].fillna(work["iqr_emp"]).replace(0.0, 1.0)
        )
        work["mediana_prov"] = (
            work["mediana_prov"].fillna(work["mediana_cuenta"]).replace(0.0, 1.0)
        )

        work["ratio_vs_cuenta"] = work["total_pen"] / work["mediana_cuenta"]
        work["z_robusto_cuenta"] = (
            work["total_pen"] - work["mediana_cuenta"]
        ) / work["iqr_cuenta"]
        work["ratio_vs_prov"] = work["total_pen"] / work["mediana_prov"]
        work["log_monto_pen"] = np.log1p(work["total_pen"].clip(lower=0.0))
        return work

    def train(self, train_df: pd.DataFrame) -> "TaxRiskAuditor":
        """Calcula estadísticas contextuales y entrena RobustScaler + IsolationForest."""
        if train_df.empty:
            raise ValueError("No hay registros para entrenar TaxRiskAuditor.")

        base = self._prepare_base_frame(train_df)
        self._fit_contextual_stats(base)
        feat_df = self._transform_contextual_features(base)

        X = feat_df[self.feature_names].fillna(0.0).astype(float)
        scaler = RobustScaler()
        X_scaled = scaler.fit_transform(X)

        iso = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            random_state=self.random_state,
        )
        iso.fit(X_scaled)

        self.scaler = scaler
        self.iso_forest = iso
        return self

    def score_purchases(
        self,
        purchases_df: pd.DataFrame,
        bank_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Evalúa Capa 1 (SUNAT), Capa 2 (ML) y cruce Módulo 2 sobre ``purchases_df``."""
        if self.scaler is None or self.iso_forest is None:
            raise RuntimeError("TaxRiskAuditor no ha sido entrenado ni cargado.")
        if purchases_df.empty:
            return purchases_df.copy()

        base = self._prepare_base_frame(purchases_df)
        work = self._transform_contextual_features(base)

        # Capa 1A: Bancarización Ley N° 28194
        umbral_banc = np.where(
            work["moneda"] == "USD",
            self.usd_bancarizacion_limit,
            self.pen_bancarizacion_limit,
        )
        bancarizado_val = pd.to_numeric(
            work["bancarizado"], errors="coerce"
        ).fillna(0)
        work["alerta_bancarizacion"] = (
            (work["total_cp_num"] >= umbral_banc) & (bancarizado_val == 0)
        ).astype(int)

        # Capa 1B: Duplicados (misma empresa, proveedor, fecha y monto redondeado)
        work["monto_redondeado"] = work["total_cp_num"].round(2)
        dup_keys = [
            "company_ruc",
            "ruc_proveedor",
            "fecha_emision_str",
            "monto_redondeado",
        ]
        dup_counts = work.groupby(dup_keys)["id"].transform("count")
        work["orden_dup"] = work.groupby(dup_keys).cumcount()
        work["alerta_duplicado"] = (
            (dup_counts > 1) & (work["orden_dup"] >= 1)
        ).astype(int)

        # Capa 2: IsolationForest
        X = work[self.feature_names].fillna(0.0).astype(float)
        X_scaled = self.scaler.transform(X)
        work["iso_pred"] = self.iso_forest.predict(X_scaled)
        work["iso_score"] = -self.iso_forest.decision_function(X_scaled)
        work["alerta_ml_monto"] = (work["iso_pred"] == -1).astype(int)

        work["pred_solo_reglas"] = (
            (work["alerta_bancarizacion"] == 1) | (work["alerta_duplicado"] == 1)
        ).astype(int)
        work["pred_hibrido"] = (
            (work["alerta_bancarizacion"] == 1)
            | (work["alerta_duplicado"] == 1)
            | (work["alerta_ml_monto"] == 1)
        ).astype(int)

        # Verificación cruzada con Módulo 2 (Q4)
        confirmed_bank_map: dict[int, int] = {}
        if bank_df is not None and not bank_df.empty:
            confirmed = bank_df[
                (bank_df["sire_purchase_id"].notna())
                & (
                    bank_df["estado_conciliacion"].fillna("").astype(str)
                    == "CONCILIADO_AUTO"
                )
            ]
            for row in confirmed.itertuples(index=False):
                confirmed_bank_map[int(row.sire_purchase_id)] = int(row.id)

        # Mapa de cualquier bank_transaction vinculado para trazabilidad en risk_alerts
        any_bank_map: dict[int, int] = {}
        if bank_df is not None and not bank_df.empty:
            linked = bank_df[bank_df["sire_purchase_id"].notna()]
            for row in linked.itertuples(index=False):
                any_bank_map[int(row.sire_purchase_id)] = int(row.id)

        work["linked_bank_tx_id"] = work["id"].map(any_bank_map)

        estado_conc = (
            work["estado_conciliacion"].fillna("PENDIENTE").astype(str)
            if "estado_conciliacion" in work.columns
            else pd.Series("PENDIENTE", index=work.index)
        )
        has_confirmed_cruce = (estado_conc == "CONCILIADO_AUTO") | (
            work["id"].isin(confirmed_bank_map)
        )
        is_q4 = work["fecha_emision_str"] >= self.q4_start_date
        work["alerta_sin_cruce_bancario"] = (
            is_q4
            & (work["total_pen"] >= self.pen_bancarizacion_limit)
            & (bancarizado_val == 1)
            & (~has_confirmed_cruce)
        ).astype(int)

        return work

    def generate_alerts(
        self,
        purchases_df: pd.DataFrame,
        bank_df: pd.DataFrame | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Genera la tabla estructurada de alertas para SQLite y Excel."""
        scored = self.score_purchases(purchases_df, bank_df=bank_df)
        alert_cols = [
            "company_ruc",
            "sire_purchase_id",
            "bank_transaction_id",
            "periodo",
            "fecha_emision",
            "comprobante",
            "ruc_proveedor",
            "razon_social_proveedor",
            "cuenta_activa",
            "moneda",
            "total_cp",
            "total_pen",
            "alert_type",
            "severity",
            "score",
            "description",
            "status",
            "es_q4",
            "ratio_vs_cuenta",
            "ratio_vs_prov",
        ]
        if scored.empty:
            return scored, pd.DataFrame(columns=alert_cols)

        alerts: list[dict[str, Any]] = []
        for row in scored.itertuples(index=False):
            purchase_id = int(row.id)
            company_ruc = str(row.company_ruc)
            periodo = str(getattr(row, "periodo", ""))
            fecha_emision = str(row.fecha_emision_str)
            comprobante = f"{getattr(row, 'serie', '')}-{getattr(row, 'numero', '')}"
            ruc_prov = str(row.ruc_proveedor)
            razon_prov = str(getattr(row, "razon_social_proveedor", ""))
            cuenta = str(row.cuenta_activa)
            moneda = str(row.moneda)
            total_cp = round(float(row.total_cp_num), 2)
            total_pen = round(float(row.total_pen), 2)
            medio_pago = str(getattr(row, "medio_pago", "") or "N/A")
            es_q4 = int(fecha_emision >= self.q4_start_date)
            ratio_cta = round(float(row.ratio_vs_cuenta), 4)
            ratio_prov = round(float(row.ratio_vs_prov), 4)
            linked_bank_id = (
                int(row.linked_bank_tx_id)
                if pd.notna(row.linked_bank_tx_id)
                else None
            )

            def add_alert(
                *,
                alert_type: str,
                severity: str,
                score: float,
                description: str,
            ) -> None:
                alerts.append(
                    {
                        "company_ruc": company_ruc,
                        "sire_purchase_id": purchase_id,
                        "bank_transaction_id": linked_bank_id,
                        "periodo": periodo,
                        "fecha_emision": fecha_emision,
                        "comprobante": comprobante,
                        "ruc_proveedor": ruc_prov,
                        "razon_social_proveedor": razon_prov,
                        "cuenta_activa": cuenta,
                        "moneda": moneda,
                        "total_cp": total_cp,
                        "total_pen": total_pen,
                        "alert_type": alert_type,
                        "severity": severity,
                        "score": round(float(score), 6),
                        "description": description,
                        "status": "OPEN",
                        "es_q4": es_q4,
                        "ratio_vs_cuenta": ratio_cta,
                        "ratio_vs_prov": ratio_prov,
                    }
                )

            if int(row.alerta_bancarizacion) == 1:
                umbral_txt = "USD 500" if moneda == "USD" else "S/ 2,000"
                rule_score = 1.0 + min(total_pen / 50000.0, 0.45)
                add_alert(
                    alert_type=ALERT_TYPE_BANCARIZACION,
                    severity="ALTA",
                    score=rule_score,
                    description=(
                        f"Infracción Ley 28194: operación {comprobante} por {moneda} "
                        f"{total_cp:,.2f} (S/ {total_pen:,.2f}, umbral >= {umbral_txt}) "
                        f"sin medio bancarizado (medio_pago={medio_pago}); gasto no deducible."
                    ),
                )

            if int(row.alerta_duplicado) == 1:
                dup_score = 0.95 + min(total_pen / 100000.0, 0.25)
                add_alert(
                    alert_type=ALERT_TYPE_DUPLICADO,
                    severity="ALTA",
                    score=dup_score,
                    description=(
                        f"Posible duplicado SUNAT: comprobante {comprobante} de "
                        f"{razon_prov} (RUC {ruc_prov}) repite fecha {fecha_emision} "
                        f"y monto {moneda} {total_cp:,.2f}."
                    ),
                )

            if int(row.alerta_ml_monto) == 1:
                severity_ml = (
                    "ALTA" if ratio_cta >= self.high_ratio_threshold else "MEDIA"
                )
                med_cta = float(row.mediana_cuenta)
                add_alert(
                    alert_type=ALERT_TYPE_ML,
                    severity=severity_ml,
                    score=max(0.0001, float(row.iso_score)),
                    description=(
                        f"Gasto atípico ML: monto S/ {total_pen:,.2f} equivale a "
                        f"{ratio_cta:.1f}x la mediana de la cuenta {cuenta} "
                        f"(S/ {med_cta:,.2f}) en esta empresa."
                    ),
                )

            if int(row.alerta_sin_cruce_bancario) == 1:
                estado_conc = str(getattr(row, "estado_conciliacion", "PENDIENTE"))
                add_alert(
                    alert_type=ALERT_TYPE_SIN_CRUCE,
                    severity="BAJA",
                    score=0.25 + min(total_pen / 100000.0, 0.15),
                    description=(
                        f"Sin cruce bancario en Q4 (Módulo 2): comprobante {comprobante} "
                        f"por S/ {total_pen:,.2f} figura bancarizado en SIRE pero sin "
                        f"conciliación confirmada (estado={estado_conc})."
                    ),
                )

        alerts_df = pd.DataFrame(alerts, columns=alert_cols)
        if not alerts_df.empty:
            alerts_df["_sev_rank"] = alerts_df["severity"].map(SEVERITY_ORDER).fillna(9)
            alerts_df = (
                alerts_df.sort_values(
                    by=["_sev_rank", "score", "total_pen", "sire_purchase_id"],
                    ascending=[True, False, False, True],
                )
                .drop(columns=["_sev_rank"])
                .reset_index(drop=True)
            )
        return scored, alerts_df

    @staticmethod
    def evaluate_detection(scored_df: pd.DataFrame) -> dict[str, Any]:
        """Calcula Precisión, Recall, F1 y cobertura por tipo contra ``is_anomaly``."""
        if scored_df.empty or "is_anomaly" not in scored_df.columns:
            return {}

        def _metrics(sub: pd.DataFrame, pred_col: str) -> dict[str, Any]:
            y_true = sub["is_anomaly"].astype(int)
            y_pred = sub[pred_col].astype(int)
            return {
                "total_rows": int(len(sub)),
                "real_anomalies": int(y_true.sum()),
                "predicted_anomalies": int(y_pred.sum()),
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            }

        result: dict[str, Any] = {
            "all_reglas": _metrics(scored_df, "pred_solo_reglas"),
            "all_ml": _metrics(scored_df, "alerta_ml_monto"),
            "all_hibrido": _metrics(scored_df, "pred_hibrido"),
        }

        q4_sub = scored_df[
            scored_df["fecha_emision_str"] >= "2026-10-01"
        ]
        if not q4_sub.empty:
            result["q4_reglas"] = _metrics(q4_sub, "pred_solo_reglas")
            result["q4_ml"] = _metrics(q4_sub, "alerta_ml_monto")
            result["q4_hibrido"] = _metrics(q4_sub, "pred_hibrido")

        anom_rows = scored_df[scored_df["is_anomaly"].astype(int) == 1]
        if not anom_rows.empty and "anomaly_type" in anom_rows.columns:
            breakdown = (
                anom_rows.groupby("anomaly_type")
                .agg(
                    total=("id", "count"),
                    detectadas=("pred_hibrido", "sum"),
                    por_bancarizacion=("alerta_bancarizacion", "sum"),
                    por_duplicado=("alerta_duplicado", "sum"),
                    por_ml_monto=("alerta_ml_monto", "sum"),
                )
                .reset_index()
            )
            breakdown["tasa_deteccion"] = (
                breakdown["detectadas"] / breakdown["total"]
            )
            result["breakdown_by_anomaly_type"] = breakdown.to_dict(
                orient="records"
            )
        else:
            result["breakdown_by_anomaly_type"] = []

        return result

    def save(self, path: Path | str = DEFAULT_MODEL_PATH) -> Path:
        """Persiste el auditor entrenado (escalador + IsolationForest) con joblib."""
        if self.scaler is None or self.iso_forest is None:
            raise RuntimeError("No se puede guardar un TaxRiskAuditor sin entrenar.")
        resolved = Path(path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, resolved)
        return resolved

    @classmethod
    def load(cls, path: Path | str = DEFAULT_MODEL_PATH) -> "TaxRiskAuditor":
        """Carga un ``TaxRiskAuditor`` persistido con joblib."""
        resolved = Path(path)
        if not resolved.exists():
            raise FileNotFoundError(
                f"No existe el archivo del auditor: {resolved}"
            )
        loaded = joblib.load(resolved)
        if not isinstance(loaded, cls):
            raise TypeError(
                f"El artefacto en {resolved} no corresponde a TaxRiskAuditor."
            )
        return loaded

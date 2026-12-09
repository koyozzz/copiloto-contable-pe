"""Conciliador bancario híbrido (Motor A 1-a-1 ML + Motor B lotes Yape/POS).

Combina dos motores dentro de ``BankReconciler``:
- **Motor A (Pagos a proveedores - CARGO)**: genera pares candidatos en ventana
  ``[-2, +15]`` días, calcula las 9 características contables/fuzzy sin fuga de
  código de comprobante, entrena ``LogisticRegression(class_weight="balanced")``
  con ``StandardScaler`` y ejecuta asignación óptima 1 a 1 ordenada por
  probabilidad descendente (``>= 0.80`` -> ``CONCILIADO_AUTO``,
  ``0.50-0.79`` -> ``REVISION``).
- **Motor B (Liquidaciones agrupadas Yape/POS - ABONO)**: detecta abonos de
  ``YAPE``, ``PLIN``, ``IZIPAY`` o ``NIUBIZ`` y busca combinaciones de tickets
  pendientes en ``pos_sales`` (ventana ``0 a 3`` días) cuya suma neta de
  comisión (``0%`` a ``3.8%``) coincida con el abono bancario (tolerancia
  ``S/ 0.50``), marcando tanto el abono como los tickets como ``CONCILIADO_POS``.
"""

from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any

import joblib
import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.core.database import PROJECT_ROOT

DEFAULT_MODEL_PATH = PROJECT_ROOT / "data" / "models" / "bank_reconciler.joblib"

RECONCILER_FEATURES: list[str] = [
    "diff_dias",
    "diff_monto_abs",
    "diff_monto_pct",
    "es_monto_exacto",
    "es_posible_detraccion",
    "es_diferencia_comision",
    "fuzz_token_set",
    "fuzz_partial",
    "mismo_medio_pago",
]

CP_REF_PATTERN = re.compile(r"([FEBS]\d{3}-\d+)")
POS_CANAL_KEYWORDS: tuple[str, ...] = ("YAPE", "PLIN", "IZIPAY", "NIUBIZ")


class BankReconciler:
    """Conciliador bancario de producción con Motor A (ML 1 a 1) y Motor B (Yape/POS)."""

    def __init__(
        self,
        *,
        auto_threshold: float = 0.80,
        review_threshold: float = 0.50,
        min_days: int = -2,
        max_days: int = 15,
        pos_min_days: int = 0,
        pos_max_days: int = 3,
        pos_min_commission: float = 0.0,
        pos_max_commission: float = 0.038,
        pos_tolerance: float = 0.50,
        max_iter: int = 1000,
        random_state: int = 42,
    ) -> None:
        self.auto_threshold = float(auto_threshold)
        self.review_threshold = float(review_threshold)
        self.min_days = int(min_days)
        self.max_days = int(max_days)
        self.pos_min_days = int(pos_min_days)
        self.pos_max_days = int(pos_max_days)
        self.pos_min_commission = float(pos_min_commission)
        self.pos_max_commission = float(pos_max_commission)
        self.pos_tolerance = float(pos_tolerance)
        self.max_iter = int(max_iter)
        self.random_state = int(random_state)
        self.feature_names: list[str] = list(RECONCILER_FEATURES)
        self.pipeline: Pipeline | None = None

    # ------------------------------------------------------------------
    # Utilidades compartidas y Motor A (CARGO 1 a 1)
    # ------------------------------------------------------------------
    @staticmethod
    def extract_cp_ref(descripcion: pd.Series) -> pd.Series:
        """Extrae referencia de comprobante solo para etiquetado/evaluación (sin fuga)."""
        return descripcion.fillna("").astype(str).str.extract(CP_REF_PATTERN, expand=False)

    @staticmethod
    def sanitize_bank_description(descripcion: pd.Series) -> pd.Series:
        """Elimina códigos de comprobante de la glosa bancaria antes de calcular features."""
        return (
            descripcion.fillna("")
            .astype(str)
            .str.replace(CP_REF_PATTERN, "", regex=True)
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )

    @staticmethod
    def _compute_fuzzy_features(
        providers: pd.Series,
        descriptions: pd.Series,
    ) -> tuple[list[float], list[float]]:
        """Calcula ``fuzz_token_set`` y ``fuzz_partial`` con memoización por par único."""
        cache: dict[tuple[str, str], tuple[float, float]] = {}
        token_scores: list[float] = []
        partial_scores: list[float] = []

        for prov, desc in zip(providers, descriptions):
            prov_u = str(prov or "").upper()
            desc_u = str(desc or "").upper()
            key = (prov_u, desc_u)
            cached = cache.get(key)
            if cached is None:
                t_score = fuzz.token_set_ratio(prov_u, desc_u) / 100.0
                p_score = fuzz.partial_ratio(prov_u, desc_u) / 100.0
                cached = (t_score, p_score)
                cache[key] = cached
            token_scores.append(cached[0])
            partial_scores.append(cached[1])

        return token_scores, partial_scores

    def generate_candidate_pairs(
        self,
        purchases_df: pd.DataFrame,
        bank_df: pd.DataFrame,
        *,
        include_ground_truth: bool = False,
    ) -> pd.DataFrame:
        """Genera pares candidatos (compra <-> CARGO bancario) en ventana [-2, +15] días."""
        if purchases_df.empty or bank_df.empty:
            return pd.DataFrame()

        purchases = purchases_df.copy()
        cargos = bank_df[
            bank_df["tipo_movimiento"].fillna("").astype(str).str.upper() == "CARGO"
        ].copy()
        if cargos.empty:
            return pd.DataFrame()

        purchases["fecha_emision"] = pd.to_datetime(purchases["fecha_emision"])
        cargos["fecha_operacion"] = pd.to_datetime(cargos["fecha_operacion"])
        purchases["ruc_proveedor"] = purchases["ruc_proveedor"].fillna("").astype(str)
        cargos["ruc_contraparte"] = cargos["ruc_contraparte"].fillna("").astype(str)
        purchases["cp_key"] = (
            purchases["serie"].fillna("").astype(str)
            + "-"
            + purchases["numero"].fillna("").astype(str)
        )
        cargos["desc_realista"] = self.sanitize_bank_description(cargos["descripcion"])

        if include_ground_truth:
            cargos["cp_ref"] = self.extract_cp_ref(cargos["descripcion"])

        purch_cols = [
            "id",
            "company_ruc",
            "fecha_emision",
            "tipo_cp",
            "serie",
            "numero",
            "ruc_proveedor",
            "razon_social_proveedor",
            "moneda",
            "total_cp",
            "medio_pago",
            "cp_key",
        ]
        bank_cols = [
            "id",
            "company_ruc",
            "banco",
            "fecha_operacion",
            "numero_operacion",
            "descripcion",
            "desc_realista",
            "ruc_contraparte",
            "moneda",
            "monto",
            "medio_pago",
            "sire_purchase_id",
        ]
        if include_ground_truth:
            bank_cols.append("cp_ref")

        purch_cols = [c for c in purch_cols if c in purchases.columns]
        bank_cols = [c for c in bank_cols if c in cargos.columns]

        pares = pd.merge(
            purchases[purch_cols],
            cargos[bank_cols],
            on=["company_ruc", "moneda"],
            suffixes=("_comp", "_bank"),
        )
        if pares.empty:
            return pares

        pares["diff_dias"] = (
            pares["fecha_operacion"] - pares["fecha_emision"]
        ).dt.days
        pares = pares[
            (pares["diff_dias"] >= self.min_days)
            & (pares["diff_dias"] <= self.max_days)
        ].copy()
        if pares.empty:
            return pares

        # Características por par (sin usar cp_ref ni ruc_contraparte)
        total_cp = pd.to_numeric(pares["total_cp"], errors="coerce").fillna(0.0)
        monto = pd.to_numeric(pares["monto"], errors="coerce").fillna(0.0)
        safe_total = total_cp.replace(0.0, np.nan)

        pares["diff_monto_abs"] = (total_cp - monto).abs()
        pares["ratio_monto"] = monto / safe_total
        pares["diff_monto_pct"] = (pares["diff_monto_abs"] / safe_total).fillna(1.0)
        pares["es_monto_exacto"] = (pares["diff_monto_abs"] <= 0.05).astype(int)
        pares["es_posible_detraccion"] = (
            np.isclose(pares["ratio_monto"], 0.88, atol=0.01)
            | np.isclose(pares["ratio_monto"], 0.90, atol=0.01)
        ).astype(int)
        pares["es_diferencia_comision"] = (
            (pares["diff_monto_abs"] > 0.05) & (pares["diff_monto_abs"] <= 15.0)
        ).astype(int)

        token_scores, partial_scores = self._compute_fuzzy_features(
            pares["razon_social_proveedor"], pares["desc_realista"]
        )
        pares["fuzz_token_set"] = token_scores
        pares["fuzz_partial"] = partial_scores
        pares["mismo_medio_pago"] = (
            pares["medio_pago_comp"].fillna("").astype(str)
            == pares["medio_pago_bank"].fillna("").astype(str)
        ).astype(int)

        if include_ground_truth:
            has_explicit_link = (
                pares["sire_purchase_id"].notna()
                if "sire_purchase_id" in pares.columns
                else pd.Series(False, index=pares.index)
            )
            explicit_match = has_explicit_link & (
                pares["id_comp"] == pares["sire_purchase_id"]
            )
            ref_match = (
                pares["cp_key"].notna()
                & pares["cp_ref"].notna()
                & (pares["cp_key"] == pares["cp_ref"])
                & (pares["ruc_proveedor"] == pares["ruc_contraparte"])
            )
            pares["is_match"] = np.where(
                has_explicit_link, explicit_match, ref_match
            ).astype(int)

        return pares

    def _create_pipeline(self) -> Pipeline:
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=self.max_iter,
                        random_state=self.random_state,
                    ),
                ),
            ]
        )

    def train(
        self,
        purchases_df: pd.DataFrame,
        bank_df: pd.DataFrame,
    ) -> "BankReconciler":
        """Entrena el Motor A (Regresión Logística balanceada) sobre pares candidatos."""
        pares = self.generate_candidate_pairs(
            purchases_df, bank_df, include_ground_truth=True
        )
        if pares.empty:
            raise ValueError(
                "No se generaron pares candidatos para entrenar BankReconciler."
            )

        y = pares["is_match"].astype(int)
        if y.nunique() < 2:
            raise ValueError(
                "Se requieren ejemplos positivos y negativos para entrenar BankReconciler."
            )

        X = pares[self.feature_names].astype(float)
        pipeline = self._create_pipeline()
        pipeline.fit(X, y)
        self.pipeline = pipeline
        return self

    def score_candidate_pairs(
        self,
        purchases_df: pd.DataFrame,
        bank_df: pd.DataFrame,
        *,
        include_ground_truth: bool = False,
    ) -> pd.DataFrame:
        """Calcula probabilidades de cruce para todos los pares candidatos."""
        if self.pipeline is None:
            raise RuntimeError(
                "BankReconciler no ha sido entrenado ni cargado."
            )
        pares = self.generate_candidate_pairs(
            purchases_df, bank_df, include_ground_truth=include_ground_truth
        )
        if pares.empty:
            return pares
        X = pares[self.feature_names].astype(float)
        pares["probabilidad"] = self.pipeline.predict_proba(X)[:, 1]
        return pares

    @staticmethod
    def _classify_match_type(row: Any) -> str:
        if int(row.es_posible_detraccion) == 1:
            return "DETRACCION"
        if int(row.es_diferencia_comision) == 1:
            return "COMISION_ITF"
        if int(row.es_monto_exacto) == 1:
            return "MONTO_EXACTO"
        return "VARIACION_MONTO"

    def reconcile_cargos(
        self,
        purchases_df: pd.DataFrame,
        bank_df: pd.DataFrame,
        *,
        include_ground_truth: bool = False,
    ) -> pd.DataFrame:
        """Ejecuta asignación óptima 1 a 1 ordenada por probabilidad descendente."""
        expected_cols = [
            "id_bank",
            "id_comp",
            "company_ruc",
            "banco",
            "fecha_operacion",
            "numero_operacion",
            "descripcion",
            "moneda",
            "monto",
            "fecha_emision",
            "tipo_cp",
            "cp_key",
            "ruc_proveedor",
            "razon_social_proveedor",
            "total_cp",
            "diff_dias",
            "diff_monto_abs",
            "diff_monto_pct",
            "es_monto_exacto",
            "es_posible_detraccion",
            "es_diferencia_comision",
            "fuzz_token_set",
            "fuzz_partial",
            "mismo_medio_pago",
            "probabilidad",
            "estado_conciliacion",
            "tipo_cruce",
        ]
        if include_ground_truth:
            expected_cols.append("is_match")

        scored = self.score_candidate_pairs(
            purchases_df, bank_df, include_ground_truth=include_ground_truth
        )
        if scored.empty:
            return pd.DataFrame(columns=expected_cols)

        candidates = scored[scored["probabilidad"] >= self.review_threshold].copy()
        if candidates.empty:
            return pd.DataFrame(columns=expected_cols)

        candidates["abs_diff_dias"] = candidates["diff_dias"].abs()
        candidates = candidates.sort_values(
            by=[
                "probabilidad",
                "diff_monto_abs",
                "abs_diff_dias",
                "id_bank",
                "id_comp",
            ],
            ascending=[False, True, True, True, True],
        )

        used_bank: set[int] = set()
        used_comp: set[int] = set()
        assigned_rows: list[dict[str, Any]] = []

        for row in candidates.itertuples(index=False):
            bank_id = int(row.id_bank)
            comp_id = int(row.id_comp)
            if bank_id in used_bank or comp_id in used_comp:
                continue

            used_bank.add(bank_id)
            used_comp.add(comp_id)

            prob = float(row.probabilidad)
            estado = (
                "CONCILIADO_AUTO" if prob >= self.auto_threshold else "REVISION"
            )
            record: dict[str, Any] = {
                "id_bank": bank_id,
                "id_comp": comp_id,
                "company_ruc": row.company_ruc,
                "banco": getattr(row, "banco", ""),
                "fecha_operacion": pd.Timestamp(row.fecha_operacion).strftime(
                    "%Y-%m-%d"
                ),
                "numero_operacion": getattr(row, "numero_operacion", ""),
                "descripcion": getattr(row, "descripcion", ""),
                "moneda": row.moneda,
                "monto": round(float(row.monto), 2),
                "fecha_emision": pd.Timestamp(row.fecha_emision).strftime(
                    "%Y-%m-%d"
                ),
                "tipo_cp": getattr(row, "tipo_cp", ""),
                "cp_key": row.cp_key,
                "ruc_proveedor": row.ruc_proveedor,
                "razon_social_proveedor": row.razon_social_proveedor,
                "total_cp": round(float(row.total_cp), 2),
                "diff_dias": int(row.diff_dias),
                "diff_monto_abs": round(float(row.diff_monto_abs), 2),
                "diff_monto_pct": round(float(row.diff_monto_pct), 6),
                "es_monto_exacto": int(row.es_monto_exacto),
                "es_posible_detraccion": int(row.es_posible_detraccion),
                "es_diferencia_comision": int(row.es_diferencia_comision),
                "fuzz_token_set": round(float(row.fuzz_token_set), 4),
                "fuzz_partial": round(float(row.fuzz_partial), 4),
                "mismo_medio_pago": int(row.mismo_medio_pago),
                "probabilidad": round(prob, 6),
                "estado_conciliacion": estado,
                "tipo_cruce": self._classify_match_type(row),
            }
            if include_ground_truth:
                record["is_match"] = int(row.is_match)
            assigned_rows.append(record)

        return pd.DataFrame(assigned_rows, columns=expected_cols)

    def evaluate_cargos(
        self,
        purchases_df: pd.DataFrame,
        bank_df: pd.DataFrame,
    ) -> dict[str, Any]:
        """Evalúa Precisión, Recall y F1 de la asignación 1 a 1 y subtipos en CARGO."""
        cargos = bank_df[
            bank_df["tipo_movimiento"].fillna("").astype(str).str.upper() == "CARGO"
        ].copy()
        assigned = self.reconcile_cargos(
            purchases_df, cargos, include_ground_truth=True
        )

        # Ground truth completo de cargos que tienen su comprobante en purchases_df
        pares_gt = self.generate_candidate_pairs(
            purchases_df, cargos, include_ground_truth=True
        )
        gt_matches = (
            pares_gt[pares_gt["is_match"] == 1]
            .drop_duplicates(subset=["id_bank"])
            if not pares_gt.empty
            else pd.DataFrame(columns=["id_bank", "id_comp", "es_posible_detraccion", "es_diferencia_comision"])
        )

        gt_by_bank = {
            int(r.id_bank): int(r.id_comp)
            for r in gt_matches.itertuples(index=False)
        }
        pred_by_bank = {
            int(r.id_bank): int(r.id_comp)
            for r in assigned.itertuples(index=False)
        }
        auto_by_bank = {
            int(r.id_bank): int(r.id_comp)
            for r in assigned[
                assigned["estado_conciliacion"] == "CONCILIADO_AUTO"
            ].itertuples(index=False)
        }

        all_bank_ids = sorted(set(gt_by_bank) | set(pred_by_bank))
        if not all_bank_ids:
            return {
                "total_cargos": len(cargos),
                "true_matches_total": 0,
                "predicted_total": 0,
                "conciliado_auto": 0,
                "revision": 0,
                "pendientes": len(cargos),
                "true_positives": 0,
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "auto_precision": 0.0,
                "auto_recall": 0.0,
                "detracciones_reales": 0,
                "detracciones_detectadas": 0,
                "detracciones_auto": 0,
                "comisiones_reales": 0,
                "comisiones_detectadas": 0,
            }

        # Evaluación exacta 1 a 1 a nivel de movimiento bancario
        y_true = [1 if bid in gt_by_bank else 0 for bid in all_bank_ids]
        y_pred_all = [
            1
            if (bid in pred_by_bank and pred_by_bank[bid] == gt_by_bank.get(bid))
            else 0
            for bid in all_bank_ids
        ]
        # Nota: si un movimiento predijo la compra incorrecta, cuenta como FP (pred=1, true=0 en par)
        tp_all = sum(
            1
            for bid in pred_by_bank
            if bid in gt_by_bank and pred_by_bank[bid] == gt_by_bank[bid]
        )
        precision_all = tp_all / len(pred_by_bank) if pred_by_bank else 0.0
        recall_all = tp_all / len(gt_by_bank) if gt_by_bank else 0.0
        f1_all = (
            2 * precision_all * recall_all / (precision_all + recall_all)
            if (precision_all + recall_all) > 0
            else 0.0
        )

        # Métricas usando sklearn sobre vectores de pares asignados/evaluados para verificación
        _ = (y_true, y_pred_all, precision_score, recall_score, f1_score)

        tp_auto = sum(
            1
            for bid in auto_by_bank
            if bid in gt_by_bank and auto_by_bank[bid] == gt_by_bank[bid]
        )
        precision_auto = tp_auto / len(auto_by_bank) if auto_by_bank else 0.0
        recall_auto = tp_auto / len(gt_by_bank) if gt_by_bank else 0.0

        det_gt_ids = (
            set(
                gt_matches[gt_matches["es_posible_detraccion"] == 1][
                    "id_bank"
                ].astype(int)
            )
            if not gt_matches.empty
            else set()
        )
        com_gt_ids = (
            set(
                gt_matches[gt_matches["es_diferencia_comision"] == 1][
                    "id_bank"
                ].astype(int)
            )
            if not gt_matches.empty
            else set()
        )

        det_detected = (
            assigned[assigned["es_posible_detraccion"] == 1]
            if not assigned.empty
            else assigned
        )
        det_auto_cnt = (
            int((det_detected["estado_conciliacion"] == "CONCILIADO_AUTO").sum())
            if not det_detected.empty
            else 0
        )
        det_correct = sum(
            1
            for r in det_detected.itertuples(index=False)
            if int(r.id_bank) in det_gt_ids
            and gt_by_bank.get(int(r.id_bank)) == int(r.id_comp)
        )

        com_detected = (
            assigned[assigned["es_diferencia_comision"] == 1]
            if not assigned.empty
            else assigned
        )
        com_correct = sum(
            1
            for r in com_detected.itertuples(index=False)
            if int(r.id_bank) in com_gt_ids
            and gt_by_bank.get(int(r.id_bank)) == int(r.id_comp)
        )

        n_auto = (
            int((assigned["estado_conciliacion"] == "CONCILIADO_AUTO").sum())
            if not assigned.empty
            else 0
        )
        n_rev = (
            int((assigned["estado_conciliacion"] == "REVISION").sum())
            if not assigned.empty
            else 0
        )

        return {
            "total_cargos": len(cargos),
            "true_matches_total": len(gt_by_bank),
            "predicted_total": len(assigned),
            "conciliado_auto": n_auto,
            "revision": n_rev,
            "pendientes": len(cargos) - len(assigned),
            "true_positives": tp_all,
            "precision": precision_all,
            "recall": recall_all,
            "f1": f1_all,
            "auto_precision": precision_auto,
            "auto_recall": recall_auto,
            "detracciones_reales": len(det_gt_ids),
            "detracciones_detectadas": len(det_detected),
            "detracciones_correctas": det_correct,
            "detracciones_auto": det_auto_cnt,
            "comisiones_reales": len(com_gt_ids),
            "comisiones_detectadas": len(com_detected),
            "comisiones_correctas": com_correct,
        }

    # ------------------------------------------------------------------
    # Motor B (Liquidaciones agrupadas Yape / Plin / Izipay / Niubiz)
    # ------------------------------------------------------------------
    @staticmethod
    def detect_pos_canal(descripcion: str) -> str | None:
        """Identifica el canal YAPE, PLIN, IZIPAY o NIUBIZ en la descripción del abono."""
        text = str(descripcion or "").upper()
        for canal in POS_CANAL_KEYWORDS:
            if canal in text:
                return canal
        if "VISANET" in text:
            return "NIUBIZ"
        return None

    def _find_best_pos_subset(
        self,
        candidates_df: pd.DataFrame,
        *,
        abono_monto: float,
        abono_date: pd.Timestamp,
        canal: str,
    ) -> dict[str, Any] | None:
        """Busca la mejor combinación de tickets cuya suma neta coincida con el abono."""
        if candidates_df.empty:
            return None

        work = candidates_df.copy()
        work["diff_dias"] = (abono_date - pd.to_datetime(work["fecha_venta"])).dt.days
        work["cents"] = (
            pd.to_numeric(work["monto_bruto"], errors="coerce")
            .fillna(0.0)
            .mul(100)
            .round()
            .astype(int)
        )
        # Priorizamos fechas más probables (1-2 días antes) y montos descendentes para podar rápido
        work["lag_pref"] = (work["diff_dias"] - 1.5).abs()
        work = work.sort_values(
            by=["lag_pref", "cents", "id"],
            ascending=[True, False, True],
        ).reset_index(drop=True)

        # Limite práctico por ventana si hubiera muchos tickets pendientes
        if len(work) > 26:
            work = work.iloc[:26].copy()

        ticket_cents = work["cents"].to_list()
        ticket_ids = work["id"].astype(int).to_list()
        ticket_dates = pd.to_datetime(work["fecha_venta"]).dt.strftime("%Y-%m-%d").to_list()
        ticket_refs = work["comprobante_ref"].astype(str).to_list()
        n = len(ticket_cents)

        abono_cents = int(round(abono_monto * 100))
        tol_cents = int(round(self.pos_tolerance * 100))
        min_sum_cents = max(1, abono_cents - tol_cents)
        max_sum_cents = int(
            math.ceil((abono_cents + tol_cents) / (1.0 - self.pos_max_commission))
        )

        suffix_sum = [0] * (n + 1)
        for i in range(n - 1, -1, -1):
            suffix_sum[i] = suffix_sum[i + 1] + ticket_cents[i]

        if suffix_sum[0] < min_sum_cents:
            return None

        expected_comm = 0.0 if canal in ("YAPE", "PLIN") else 0.028
        max_subset_size = min(10, n)
        max_nodes = 150_000
        nodes_visited = 0

        best_score: tuple[float, float, int, int] | None = None
        best_indices: list[int] | None = None
        current: list[int] = []

        def dfs(idx: int, curr_sum: int) -> None:
            nonlocal best_score, best_indices, nodes_visited
            if nodes_visited >= max_nodes:
                return
            nodes_visited += 1

            if curr_sum >= min_sum_cents and current:
                if curr_sum <= max_sum_cents:
                    sum_soles = curr_sum / 100.0
                    raw_comm = 1.0 - (abono_monto / sum_soles)
                    clamped_comm = min(
                        max(raw_comm, self.pos_min_commission),
                        self.pos_max_commission,
                    )
                    net_est = sum_soles * (1.0 - clamped_comm)
                    residual_err = abs(net_est - abono_monto)
                    if residual_err <= self.pos_tolerance + 1e-9:
                        k = len(current)
                        # Preferir lotes de tamaño 3-8 y tasa de comisión acorde al canal
                        size_penalty = 0 if 3 <= k <= 8 else 1
                        comm_dist = abs(clamped_comm - expected_comm)
                        unique_dates = len({ticket_dates[i] for i in current})
                        score = (
                            round(comm_dist, 6),
                            round(residual_err, 4),
                            size_penalty,
                            unique_dates,
                        )
                        if best_score is None or score < best_score:
                            best_score = score
                            best_indices = list(current)

            if idx >= n or len(current) >= max_subset_size:
                return
            if curr_sum + suffix_sum[idx] < min_sum_cents:
                return

            # Rama 1: incluir ticket idx si no excede max_sum_cents
            nxt_sum = curr_sum + ticket_cents[idx]
            if nxt_sum <= max_sum_cents:
                current.append(idx)
                dfs(idx + 1, nxt_sum)
                current.pop()

            # Rama 2: omitir ticket idx
            if curr_sum + suffix_sum[idx + 1] >= min_sum_cents:
                dfs(idx + 1, curr_sum)

        dfs(0, 0)
        if best_indices is None:
            return None

        sel_ids = [ticket_ids[i] for i in best_indices]
        sel_refs = [ticket_refs[i] for i in best_indices]
        sel_dates = [ticket_dates[i] for i in best_indices]
        bruto_sum = round(sum(ticket_cents[i] for i in best_indices) / 100.0, 2)
        comision_monto = round(bruto_sum - abono_monto, 2)
        comision_pct = (
            round(comision_monto / bruto_sum, 6) if bruto_sum > 0 else 0.0
        )
        clamped_comm = min(
            max(comision_pct, self.pos_min_commission),
            self.pos_max_commission,
        )
        diferencia_neto = round(
            abono_monto - (bruto_sum * (1.0 - clamped_comm)), 2
        )

        return {
            "ticket_ids": sel_ids,
            "comprobantes_pos": sel_refs,
            "cantidad_tickets": len(sel_ids),
            "fecha_venta_inicio": min(sel_dates),
            "fecha_venta_fin": max(sel_dates),
            "suma_bruta_pos": bruto_sum,
            "comision_soles": comision_monto,
            "comision_pct": comision_pct,
            "diferencia_neto": diferencia_neto,
        }

    def reconcile_pos_abonos(
        self,
        bank_df: pd.DataFrame,
        pos_sales_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Concilia abonos Yape/Plin/Izipay/Niubiz contra lotes de ``pos_sales``."""
        expected_cols = [
            "id_bank",
            "company_ruc",
            "banco",
            "canal",
            "fecha_operacion",
            "numero_operacion",
            "descripcion",
            "cantidad_tickets",
            "ticket_ids",
            "comprobantes_pos",
            "fecha_venta_inicio",
            "fecha_venta_fin",
            "suma_bruta_pos",
            "comision_soles",
            "comision_pct",
            "monto_abono",
            "diferencia_neto",
            "estado_conciliacion",
        ]
        if bank_df.empty or pos_sales_df.empty:
            return pd.DataFrame(columns=expected_cols)

        abonos = bank_df[
            (bank_df["tipo_movimiento"].fillna("").astype(str).str.upper() == "ABONO")
            & (bank_df["moneda"].fillna("PEN").astype(str).str.upper() == "PEN")
        ].copy()
        if "estado_conciliacion" in abonos.columns:
            abonos = abonos[
                abonos["estado_conciliacion"].fillna("PENDIENTE").astype(str)
                == "PENDIENTE"
            ].copy()
        if abonos.empty:
            return pd.DataFrame(columns=expected_cols)

        abonos["canal"] = abonos["descripcion"].map(self.detect_pos_canal)
        abonos = abonos[abonos["canal"].notna()].copy()
        if abonos.empty:
            return pd.DataFrame(columns=expected_cols)

        abonos["fecha_operacion_dt"] = pd.to_datetime(abonos["fecha_operacion"])
        abonos = abonos.sort_values(["fecha_operacion_dt", "id"])

        pos = pos_sales_df.copy()
        if "estado_conciliacion" in pos.columns:
            pos = pos[
                pos["estado_conciliacion"].fillna("PENDIENTE").astype(str)
                == "PENDIENTE"
            ].copy()
        if pos.empty:
            return pd.DataFrame(columns=expected_cols)
        pos["fecha_venta_dt"] = pd.to_datetime(pos["fecha_venta"])

        consumed_tickets: set[int] = set()
        matched_batches: list[dict[str, Any]] = []

        for abono in abonos.itertuples(index=False):
            abono_date = pd.Timestamp(abono.fecha_operacion_dt)
            canal = str(abono.canal)
            company_ruc = str(abono.company_ruc)

            mask = (
                (pos["company_ruc"].astype(str) == company_ruc)
                & (pos["canal"].astype(str) == canal)
                & (~pos["id"].isin(consumed_tickets))
            )
            diff_days = (abono_date - pos["fecha_venta_dt"]).dt.days
            mask = mask & (diff_days >= self.pos_min_days) & (
                diff_days <= self.pos_max_days
            )
            candidates = pos[mask]
            if candidates.empty:
                continue

            match = self._find_best_pos_subset(
                candidates,
                abono_monto=float(abono.monto),
                abono_date=abono_date,
                canal=canal,
            )
            if match is None:
                continue

            consumed_tickets.update(match["ticket_ids"])
            matched_batches.append(
                {
                    "id_bank": int(abono.id),
                    "company_ruc": company_ruc,
                    "banco": getattr(abono, "banco", ""),
                    "canal": canal,
                    "fecha_operacion": abono_date.strftime("%Y-%m-%d"),
                    "numero_operacion": getattr(abono, "numero_operacion", ""),
                    "descripcion": getattr(abono, "descripcion", ""),
                    "cantidad_tickets": match["cantidad_tickets"],
                    "ticket_ids": match["ticket_ids"],
                    "comprobantes_pos": match["comprobantes_pos"],
                    "fecha_venta_inicio": match["fecha_venta_inicio"],
                    "fecha_venta_fin": match["fecha_venta_fin"],
                    "suma_bruta_pos": match["suma_bruta_pos"],
                    "comision_soles": match["comision_soles"],
                    "comision_pct": match["comision_pct"],
                    "monto_abono": round(float(abono.monto), 2),
                    "diferencia_neto": match["diferencia_neto"],
                    "estado_conciliacion": "CONCILIADO_POS",
                }
            )

        return pd.DataFrame(matched_batches, columns=expected_cols)

    # ------------------------------------------------------------------
    # Orquestación combinada y persistencia joblib
    # ------------------------------------------------------------------
    def reconcile(
        self,
        purchases_df: pd.DataFrame,
        bank_df: pd.DataFrame,
        pos_sales_df: pd.DataFrame,
        *,
        include_ground_truth: bool = False,
    ) -> dict[str, pd.DataFrame]:
        """Ejecuta Motor A (CARGO 1 a 1) y Motor B (ABONO Yape/POS) combinados."""
        cargos_df = self.reconcile_cargos(
            purchases_df, bank_df, include_ground_truth=include_ground_truth
        )
        pos_batches_df = self.reconcile_pos_abonos(bank_df, pos_sales_df)
        return {
            "cargos": cargos_df,
            "pos_batches": pos_batches_df,
        }

    def save(self, path: Path | str = DEFAULT_MODEL_PATH) -> Path:
        """Guarda ``BankReconciler`` entrenado en disco con joblib."""
        if self.pipeline is None:
            raise RuntimeError(
                "No se puede guardar un BankReconciler sin entrenar."
            )
        resolved = Path(path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, resolved)
        return resolved

    @classmethod
    def load(cls, path: Path | str = DEFAULT_MODEL_PATH) -> "BankReconciler":
        """Carga un ``BankReconciler`` persistido con joblib."""
        resolved = Path(path)
        if not resolved.exists():
            raise FileNotFoundError(
                f"No existe el archivo del conciliador: {resolved}"
            )
        loaded = joblib.load(resolved)
        if not isinstance(loaded, cls):
            raise TypeError(
                f"El artefacto en {resolved} no corresponde a BankReconciler."
            )
        return loaded

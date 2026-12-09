"""Clasificador contable PCGE para compras SIRE en producción.

Implementa ``PCGEClassifier`` con ``ColumnTransformer`` combinando:
- TF-IDF de palabras (n-grams 1-2, max_features=2500, min_df=2) sobre texto completo.
- TF-IDF de caracteres (analyzer="char_wb", n-grams 3-5, max_features=2500, min_df=3)
  para tolerar errores de tipeo en glosas.
- OneHotEncoder sobre variables categóricas de empresa, rubro, proveedor y comprobante.
- StandardScaler sobre ``log_monto_pen`` (convirtiendo USD a PEN con ``tipo_cambio``).
- LogisticRegression con ``class_weight="balanced"``, serialización con ``joblib`` y
  mapeo automático de destinos PCGE.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.core.database import PROJECT_ROOT

DEFAULT_MODEL_PATH = PROJECT_ROOT / "data" / "models" / "pcge_classifier.joblib"

CATEGORICAL_COLS = ["company_ruc", "rubro", "ruc_proveedor", "tipo_cp"]
TEXT_COL = "texto_completo"
NUMERIC_COLS = ["log_monto_pen"]
FEATURE_COLS = [TEXT_COL, *NUMERIC_COLS, *CATEGORICAL_COLS]


@dataclass(frozen=True)
class PCGEDestino:
    """Par de cuentas de asiento de destino PCGE para una cuenta 60/63/65."""

    cuenta_destino: str
    cuenta_contrapartida: str


_EXACT_DESTINO_MAP: dict[str, PCGEDestino] = {
    "6011": PCGEDestino(cuenta_destino="20111", cuenta_contrapartida="6111"),
    "6021": PCGEDestino(cuenta_destino="24111", cuenta_contrapartida="6121"),
    "6031": PCGEDestino(cuenta_destino="25111", cuenta_contrapartida="6131"),
    "6032": PCGEDestino(cuenta_destino="25211", cuenta_contrapartida="6132"),
    "6371": PCGEDestino(cuenta_destino="951", cuenta_contrapartida="791"),
}


def map_pcge_destino(cuenta_gasto: str) -> PCGEDestino:
    """Resuelve la cuenta destino y su contrapartida según el PCGE peruano.

    Reglas:
        - ``6011`` -> ``20111`` (contra ``6111``)
        - ``6021`` -> ``24111`` (contra ``6121``)
        - ``6031`` / ``6032`` -> ``25111`` / ``25211`` (contra ``6131`` / ``6132``)
        - ``6371`` (Publicidad) -> ``951`` (Gastos de ventas, contra ``791``)
        - ``63xx`` / ``65xx`` -> ``941`` (Gastos administrativos, contra ``791``)
    """
    code = str(cuenta_gasto).strip()
    if code in _EXACT_DESTINO_MAP:
        return _EXACT_DESTINO_MAP[code]
    if code.startswith("601"):
        return PCGEDestino(cuenta_destino="20111", cuenta_contrapartida="6111")
    if code.startswith("602"):
        return PCGEDestino(cuenta_destino="24111", cuenta_contrapartida="6121")
    if code.startswith("603"):
        return PCGEDestino(cuenta_destino="25211", cuenta_contrapartida="6132")
    return PCGEDestino(cuenta_destino="941", cuenta_contrapartida="791")


class PCGEClassifier:
    """Clasificador supervisado de cuentas de gasto PCGE con umbral de confianza."""

    def __init__(
        self,
        *,
        threshold: float = 0.85,
        word_max_features: int = 2500,
        word_min_df: int = 2,
        char_max_features: int = 2500,
        char_min_df: int = 3,
        max_iter: int = 1000,
    ) -> None:
        self.threshold = float(threshold)
        self.word_max_features = int(word_max_features)
        self.word_min_df = int(word_min_df)
        self.char_max_features = int(char_max_features)
        self.char_min_df = int(char_min_df)
        self.max_iter = int(max_iter)
        self.pipeline: Pipeline | None = None
        self.classes_: np.ndarray | None = None

    @staticmethod
    def _build_features(df: pd.DataFrame) -> pd.DataFrame:
        """Construye la matriz de atributos evitando columnas con fuga de datos."""
        work = pd.DataFrame(index=df.index)

        razon = (
            df["razon_social_proveedor"].fillna("").astype(str)
            if "razon_social_proveedor" in df.columns
            else pd.Series("", index=df.index)
        )
        glosa = (
            df["glosa_items"].fillna("").astype(str)
            if "glosa_items" in df.columns
            else pd.Series("", index=df.index)
        )
        work[TEXT_COL] = (razon + " " + glosa).str.lower()

        moneda = (
            df["moneda"].fillna("PEN").astype(str).str.upper()
            if "moneda" in df.columns
            else pd.Series("PEN", index=df.index)
        )
        tipo_cambio = (
            pd.to_numeric(df["tipo_cambio"], errors="coerce").fillna(1.0)
            if "tipo_cambio" in df.columns
            else pd.Series(1.0, index=df.index)
        )
        total_cp = (
            pd.to_numeric(df["total_cp"], errors="coerce").fillna(0.0)
            if "total_cp" in df.columns
            else pd.Series(0.0, index=df.index)
        )
        total_pen = np.where(moneda == "PEN", total_cp, total_cp * tipo_cambio)
        work["log_monto_pen"] = np.log1p(np.clip(total_pen, a_min=0.0, a_max=None))

        for col in CATEGORICAL_COLS:
            if col in df.columns:
                work[col] = df[col].fillna("").astype(str)
            else:
                work[col] = "DESCONOCIDO"

        return work[FEATURE_COLS]

    def _create_pipeline(self) -> Pipeline:
        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "texto_word",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        max_features=self.word_max_features,
                        min_df=self.word_min_df,
                    ),
                    TEXT_COL,
                ),
                (
                    "texto_char",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        max_features=self.char_max_features,
                        min_df=self.char_min_df,
                    ),
                    TEXT_COL,
                ),
                ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
                ("num", StandardScaler(), NUMERIC_COLS),
            ]
        )
        return Pipeline(
            steps=[
                ("prep", preprocessor),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=self.max_iter,
                        class_weight="balanced",
                    ),
                ),
            ]
        )

    def train(
        self,
        df: pd.DataFrame,
        target_col: str = "cuenta_gasto_final",
    ) -> "PCGEClassifier":
        """Entrena el pipeline con registros etiquetados de ``df``."""
        if target_col not in df.columns:
            raise ValueError(f"Falta la columna objetivo '{target_col}' en el DataFrame.")

        labeled = df[df[target_col].notna()].copy()
        if labeled.empty:
            raise ValueError("No hay registros etiquetados para entrenar PCGEClassifier.")

        X = self._build_features(labeled)
        y = labeled[target_col].astype(str)

        pipeline = self._create_pipeline()
        pipeline.fit(X, y)

        self.pipeline = pipeline
        self.classes_ = pipeline.named_steps["clf"].classes_
        return self

    def predict_with_confidence(
        self,
        df: pd.DataFrame,
        threshold: float | None = None,
    ) -> pd.DataFrame:
        """Predice cuenta de gasto, cuenta destino, confianza y estado de revisión."""
        if self.pipeline is None or self.classes_ is None:
            raise RuntimeError("El modelo PCGEClassifier no ha sido entrenado ni cargado.")

        eff_threshold = self.threshold if threshold is None else float(threshold)
        expected_cols = [
            "cuenta_gasto_pred",
            "cuenta_destino_pred",
            "confianza",
            "estado_revision",
        ]
        if df.empty:
            return pd.DataFrame(columns=expected_cols, index=df.index)

        X = self._build_features(df)
        probas = self.pipeline.predict_proba(X)
        best_idx = np.argmax(probas, axis=1)

        cuenta_gasto_pred = self.classes_[best_idx].astype(str)
        confianza = probas[np.arange(len(df)), best_idx].astype(float)
        cuenta_destino_pred = [
            map_pcge_destino(cuenta).cuenta_destino for cuenta in cuenta_gasto_pred
        ]
        estado_revision = np.where(confianza >= eff_threshold, "auto", "revisar")

        return pd.DataFrame(
            {
                "cuenta_gasto_pred": cuenta_gasto_pred,
                "cuenta_destino_pred": cuenta_destino_pred,
                "confianza": np.round(confianza, 6),
                "estado_revision": estado_revision,
            },
            index=df.index,
        )

    def save(self, path: Path | str = DEFAULT_MODEL_PATH) -> Path:
        """Persiste el clasificador entrenado en disco mediante joblib."""
        if self.pipeline is None:
            raise RuntimeError("No se puede guardar un modelo sin entrenar.")
        resolved = Path(path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, resolved)
        return resolved

    @classmethod
    def load(cls, path: Path | str = DEFAULT_MODEL_PATH) -> "PCGEClassifier":
        """Carga un clasificador ``PCGEClassifier`` persistido con joblib."""
        resolved = Path(path)
        if not resolved.exists():
            raise FileNotFoundError(f"No existe el archivo del modelo: {resolved}")
        loaded = joblib.load(resolved)
        if not isinstance(loaded, cls):
            raise TypeError(
                f"El artefacto en {resolved} no corresponde a PCGEClassifier."
            )
        return loaded

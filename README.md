# Copiloto Contable PE

Sistema modular de Machine Learning y automatización contable para estudios contables en Perú, construido sobre Python, scikit-learn, LightGBM, SQLite y FastAPI.

## Arquitectura
- **Ingestión (src/ingestion/):** Parser de propuesta RCE del SIRE (.txt/.zip), lectura de glosas por ítem desde facturas electrónicas XML UBL 2.1 de SUNAT (lxml) y normalizador de extractos bancarios (BCP, BBVA, Interbank).
- **Módulo 1 — Clasificador PCGE y Exportador CONCAR (src/ml/classifier/, src/export/):** Pipeline TF-IDF (palabras + n-gramas de caracteres) + Regresión Logística con umbral de confianza (>= 0.85 auto-aprobado) y generación de asientos por partida doble cuadrados para carga masiva en CONCAR.
- **Módulo 2 — Conciliador Bancario + Yape/POS (src/ml/reconciler/):** Emparejamiento probabilístico 1 a 1 con RapidFuzz (incluyendo detracciones y comisiones) y solver combinatorio para liquidaciones agrupadas de Yape, Plin, Izipay y Niubiz.
- **Módulo 3 — Pre-Auditoría Tributaria y ML (src/ml/auditor/):** Motor híbrido que combina reglas deterministas SUNAT (bancarización Ley N° 28194 y duplicados) con IsolationForest contextualizado por empresa y cuenta PCGE.
- **API REST (src/api/main.py):** Endpoints en FastAPI para procesamiento de archivos y consulta de tableros por empresa/periodo.

## Instalación y uso rápido

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt

    # Ejecutar pipeline completo sobre archivos de muestra
    python run_pipeline.py

    # Levantar API REST (Swagger en http://127.0.0.1:8000/docs)
    uvicorn src.api.main:app --reload

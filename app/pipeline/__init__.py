"""
Pipeline package.
"""
from app.pipeline.orchestrator import run_pipeline
from app.pipeline.ingestion import ingest, SUPPORTED_DOMAINS
from app.pipeline.feature_extraction import extract_features_batch
from app.pipeline.classifier import Classifier
from app.pipeline.reporter import generate_report, save_report

__all__ = [
    'run_pipeline',
    'ingest',
    'extract_features_batch',
    'Classifier',
    'generate_report',
    'save_report',
    'SUPPORTED_DOMAINS',
]

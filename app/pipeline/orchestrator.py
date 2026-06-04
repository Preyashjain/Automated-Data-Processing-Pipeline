"""
Pipeline orchestrator: coordinates all stages of the data processing pipeline.
"""
from typing import List, Dict, Any, Optional
from datetime import datetime
import time
import uuid
from app.utils.logger import setup_logger, ContextualLogger
from app.pipeline.ingestion import ingest
from app.pipeline.feature_extraction import extract_features_batch
from app.pipeline.classifier import Classifier
from app.pipeline.reporter import generate_report, save_report

logger = setup_logger(__name__)


def run_pipeline(
    raw_records: List[dict],
    job_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Run the complete data processing pipeline.
    
    Stages:
        1. Ingest: validate and clean records
        2. Extract: extract features using spaCy and HuggingFace
        3. Classify: predict domain labels
        4. Report: generate structured report
    
    Args:
        raw_records: List of raw records to process.
        job_id: Optional job identifier. If not provided, will be generated.
        
    Returns:
        Final report dict with predictions and metadata.
    """
    if job_id is None:
        job_id = str(uuid.uuid4())
    
    ctx_logger = ContextualLogger(logger, job_id)
    ctx_logger.info("Pipeline started", {'total_raw_records': len(raw_records)})
    
    start_time = time.time()
    
    try:
        # Stage 1: Ingest
        stage_start = time.time()
        ctx_logger.log_stage('ingest', 'Starting data ingestion')
        valid_records, invalid_records = ingest(raw_records)
        stage_duration = time.time() - stage_start
        ctx_logger.log_stage(
            'ingest',
            f'Data ingestion completed in {stage_duration:.2f}s',
            extra_data={'valid': len(valid_records), 'invalid': len(invalid_records)},
        )
        
        if not valid_records:
            raise ValueError("No valid records after ingestion")
        
        # Stage 2: Feature Extraction
        stage_start = time.time()
        ctx_logger.log_stage('feature_extraction', 'Starting feature extraction')
        enriched_records = extract_features_batch(valid_records)
        stage_duration = time.time() - stage_start
        ctx_logger.log_stage(
            'feature_extraction',
            f'Feature extraction completed in {stage_duration:.2f}s',
            extra_data={'records_processed': len(enriched_records)},
        )
        
        # Stage 3: Classification
        stage_start = time.time()
        ctx_logger.log_stage('classification', 'Starting classification')
        classifier = Classifier.load_model()
        predictions = classifier.predict(enriched_records)
        stage_duration = time.time() - stage_start
        ctx_logger.log_stage(
            'classification',
            f'Classification completed in {stage_duration:.2f}s',
            extra_data={'predictions': len(predictions)},
        )
        
        # Stage 4: Reporting
        stage_start = time.time()
        ctx_logger.log_stage('reporting', 'Starting report generation')
        report = generate_report(job_id, predictions, len(valid_records))
        report_path = save_report(report)
        stage_duration = time.time() - stage_start
        ctx_logger.log_stage(
            'reporting',
            f'Report generation completed in {stage_duration:.2f}s',
            extra_data={'report_path': report_path},
        )
        
        total_duration = time.time() - start_time
        ctx_logger.info(
            f'Pipeline completed successfully in {total_duration:.2f}s',
            {
                'job_id': job_id,
                'valid_records': len(valid_records),
                'accuracy': report['accuracy_estimate'],
                'report_path': report_path,
            }
        )
        
        return report
    
    except Exception as e:
        total_duration = time.time() - start_time
        error_msg = f"Pipeline failed after {total_duration:.2f}s: {str(e)}"
        ctx_logger.error(error_msg, {'exception_type': type(e).__name__})
        raise

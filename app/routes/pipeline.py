"""
Pipeline execution routes.
"""
from flask import Blueprint, request, jsonify, current_app
from sqlalchemy.orm import Session
from datetime import datetime
import threading
import uuid
from app.models import PipelineJob
from app.pipeline.orchestrator import run_pipeline
from app.utils.logger import setup_logger

logger = setup_logger(__name__)

pipeline_bp = Blueprint('pipeline', __name__, url_prefix='/pipeline')


def run_pipeline_async(raw_records, job_id, db_session):
    """
    Run pipeline in a background thread.
    
    Args:
        raw_records: Records to process.
        job_id: Job identifier.
        db_session: Database session.
    """
    job = db_session.query(PipelineJob).filter(PipelineJob.id == job_id).first()
    
    if job:
        job.status = 'running'
        db_session.commit()
    
    try:
        report = run_pipeline(raw_records, job_id)
        
        if job:
            job.status = 'complete'
            job.accuracy_estimate = report['accuracy_estimate']
            job.report_path = f"reports/{job_id}.json"
            job.completed_at = datetime.utcnow()
            db_session.commit()
        
        logger.info(f"Pipeline job {job_id} completed")
    
    except Exception as e:
        logger.error(f"Pipeline job {job_id} failed: {str(e)}")
        if job:
            job.status = 'failed'
            job.error_message = str(e)
            job.completed_at = datetime.utcnow()
            db_session.commit()


@pipeline_bp.route('/run', methods=['POST'])
def run_pipeline_endpoint():
    """
    Trigger pipeline execution.
    
    Request body:
        {
            "records": [
                {"id": "...", "domain": "...", "text": "...", "source": "..."},
                ...
            ]
        }
    
    Returns:
        JSON response with job_id and status.
    """
    try:
        data = request.get_json()
        
        if not data or 'records' not in data:
            return jsonify({
                'status': 'error',
                'data': None,
                'error': "Request body must contain 'records' key",
            }), 400
        
        raw_records = data['records']
        
        if not isinstance(raw_records, list):
            return jsonify({
                'status': 'error',
                'data': None,
                'error': "'records' must be a list",
            }), 400
        
        if len(raw_records) == 0:
            return jsonify({
                'status': 'error',
                'data': None,
                'error': "'records' cannot be empty",
            }), 400
        
        # Generate job ID
        job_id = str(uuid.uuid4())
        
        # Create job record in database
        db_session = current_app.db_session_factory()
        job = PipelineJob(
            id=job_id,
            status='pending',
            total_records=len(raw_records),
        )
        db_session.add(job)
        db_session.commit()
        
        # Start pipeline in background thread
        thread = threading.Thread(
            target=run_pipeline_async,
            args=(raw_records, job_id, db_session),
            daemon=True,
        )
        thread.start()
        
        return jsonify({
            'status': 'running',
            'data': {
                'job_id': job_id,
                'status': 'running',
            },
            'error': None,
        }), 202
    
    except Exception as e:
        logger.error(f"Error in /pipeline/run: {str(e)}")
        return jsonify({
            'status': 'error',
            'data': None,
            'error': str(e),
        }), 500


@pipeline_bp.route('/status/<job_id>', methods=['GET'])
def get_pipeline_status(job_id):
    """
    Get pipeline job status and results.
    
    Args:
        job_id: Job identifier.
    
    Returns:
        JSON response with job status and report if complete.
    """
    try:
        db_session = current_app.db_session_factory()
        job = db_session.query(PipelineJob).filter(PipelineJob.id == job_id).first()
        
        if not job:
            return jsonify({
                'status': 'error',
                'data': None,
                'error': f"Job {job_id} not found",
            }), 404
        
        response_data = {
            'job_id': str(job.id),
            'status': job.status,
            'total_records': job.total_records,
            'created_at': job.created_at.isoformat() if job.created_at else None,
            'completed_at': job.completed_at.isoformat() if job.completed_at else None,
        }
        
        # Load report if complete
        if job.status == 'complete' and job.report_path:
            try:
                import json
                with open(job.report_path, 'r') as f:
                    report = json.load(f)
                response_data['report'] = report
            except Exception as e:
                logger.error(f"Failed to load report {job.report_path}: {str(e)}")
                response_data['report_error'] = str(e)
        
        if job.status == 'failed':
            response_data['error_message'] = job.error_message
        
        return jsonify({
            'status': job.status,
            'data': response_data,
            'error': None,
        }), 200
    
    except Exception as e:
        logger.error(f"Error in /pipeline/status/{job_id}: {str(e)}")
        return jsonify({
            'status': 'error',
            'data': None,
            'error': str(e),
        }), 500

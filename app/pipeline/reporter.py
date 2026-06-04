"""
Reporting stage: generates structured reports from pipeline results.
"""
from typing import List, Dict, Any
from datetime import datetime
import json
import os
from app.utils.logger import setup_logger

logger = setup_logger(__name__)

REPORTS_DIR = 'reports'


def generate_report(
    job_id: str,
    predictions: List[Dict[str, Any]],
    total_records: int,
) -> Dict[str, Any]:
    """
    Generate a structured report from pipeline predictions.
    
    Args:
        job_id: Unique job identifier.
        predictions: List of predictions from classifier.
        total_records: Total number of records processed.
        
    Returns:
        Report dict with summary and breakdown by domain.
    """
    # Calculate accuracy estimate (avg confidence)
    confidences = [p['confidence'] for p in predictions]
    avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
    
    # Domain breakdown
    domain_breakdown = {}
    domain_confidences = {}
    
    for pred in predictions:
        domain = pred['predicted_domain']
        if domain not in domain_breakdown:
            domain_breakdown[domain] = {'count': 0, 'confidences': []}
        domain_breakdown[domain]['count'] += 1
        domain_breakdown[domain]['confidences'].append(pred['confidence'])
    
    # Calculate avg confidence per domain
    for domain, data in domain_breakdown.items():
        avg_conf = sum(data['confidences']) / len(data['confidences'])
        domain_breakdown[domain] = {
            'count': data['count'],
            'avg_confidence': float(avg_conf),
        }
    
    # Flagged low confidence predictions
    flagged_low_confidence = [
        p['id'] for p in predictions if p['confidence'] < 0.6
    ]
    
    # Sample predictions (first 5)
    sample_predictions = predictions[:5]
    
    report = {
        'job_id': job_id,
        'total_records': total_records,
        'processed_at': datetime.utcnow().isoformat() + 'Z',
        'accuracy_estimate': float(avg_confidence),
        'domain_breakdown': domain_breakdown,
        'flagged_low_confidence': flagged_low_confidence,
        'sample_predictions': sample_predictions,
    }
    
    logger.info(f"Report generated for job {job_id}: avg_confidence={avg_confidence:.4f}")
    return report


def save_report(report: Dict[str, Any]) -> str:
    """
    Save report to JSON file.
    
    Args:
        report: Report dict.
        
    Returns:
        Path to saved report.
    """
    os.makedirs(REPORTS_DIR, exist_ok=True)
    job_id = report['job_id']
    report_path = os.path.join(REPORTS_DIR, f"{job_id}.json")
    
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    logger.info(f"Report saved to {report_path}")
    return report_path


def load_report(job_id: str) -> Dict[str, Any]:
    """
    Load a report from file.
    
    Args:
        job_id: Job identifier.
        
    Returns:
        Report dict.
    """
    report_path = os.path.join(REPORTS_DIR, f"{job_id}.json")
    
    if not os.path.exists(report_path):
        raise FileNotFoundError(f"Report not found at {report_path}")
    
    with open(report_path, 'r') as f:
        report = json.load(f)
    
    return report

"""
Data ingestion stage: validates and cleans raw records.
"""
from typing import List, Tuple
from app.utils.logger import setup_logger

logger = setup_logger(__name__)

SUPPORTED_DOMAINS = {'healthcare', 'finance', 'legal', 'tech', 'education', 'retail'}


class ValidationError(Exception):
    """Raised when a record fails validation."""
    pass


def validate_schema(record: dict) -> Tuple[bool, str]:
    """
    Validate a record against the schema.
    
    Args:
        record: A data record to validate.
        
    Returns:
        Tuple of (is_valid, error_message).
    """
    required_fields = {'id', 'domain', 'text', 'source'}
    
    if not isinstance(record, dict):
        return False, f"Record must be a dict, got {type(record)}"
    
    missing_fields = required_fields - set(record.keys())
    if missing_fields:
        return False, f"Missing required fields: {missing_fields}"
    
    if not isinstance(record['id'], str) or not record['id'].strip():
        return False, "Field 'id' must be a non-empty string"
    
    if record['domain'] not in SUPPORTED_DOMAINS:
        return False, f"Domain '{record['domain']}' not in {SUPPORTED_DOMAINS}"
    
    if not isinstance(record['text'], str) or not record['text'].strip():
        return False, "Field 'text' must be a non-empty string"
    
    if not isinstance(record['source'], str) or not record['source'].strip():
        return False, "Field 'source' must be a non-empty string"
    
    return True, ""


def ingest(raw_records: List[dict]) -> Tuple[List[dict], List[dict]]:
    """
    Ingest and validate raw records.
    
    Args:
        raw_records: List of records to validate.
        
    Returns:
        Tuple of (valid_records, invalid_records).
        Each invalid record includes an 'error' field explaining why it failed.
    """
    valid_records = []
    invalid_records = []
    
    for idx, record in enumerate(raw_records):
        is_valid, error_msg = validate_schema(record)
        
        if is_valid:
            # Clean up whitespace in text
            cleaned_record = {
                'id': record['id'].strip(),
                'domain': record['domain'].strip(),
                'text': ' '.join(record['text'].split()),  # Normalize whitespace
                'source': record['source'].strip(),
            }
            valid_records.append(cleaned_record)
        else:
            invalid_record = record.copy()
            invalid_record['error'] = error_msg
            invalid_record['record_index'] = idx
            invalid_records.append(invalid_record)
            logger.warning(f"Validation failed for record {idx}: {error_msg}")
    
    logger.info(
        f"Ingestion complete: {len(valid_records)} valid, {len(invalid_records)} invalid "
        f"out of {len(raw_records)} total"
    )
    
    return valid_records, invalid_records

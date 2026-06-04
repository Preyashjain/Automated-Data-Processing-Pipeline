"""
Tests for data ingestion stage.
"""
import pytest
from app.pipeline.ingestion import ingest, validate_schema, SUPPORTED_DOMAINS


class TestValidateSchema:
    """Tests for schema validation."""
    
    def test_valid_record(self):
        """Test validation of valid record."""
        record = {
            'id': 'test-001',
            'domain': 'healthcare',
            'text': 'Patient has condition X',
            'source': 'hospital',
        }
        is_valid, error_msg = validate_schema(record)
        assert is_valid is True
        assert error_msg == ""
    
    def test_missing_required_field(self):
        """Test validation fails when required field missing."""
        record = {
            'id': 'test-001',
            'domain': 'healthcare',
            # Missing 'text'
            'source': 'hospital',
        }
        is_valid, error_msg = validate_schema(record)
        assert is_valid is False
        assert 'Missing required fields' in error_msg
    
    def test_invalid_domain(self):
        """Test validation fails with invalid domain."""
        record = {
            'id': 'test-001',
            'domain': 'invalid_domain',
            'text': 'Some text',
            'source': 'hospital',
        }
        is_valid, error_msg = validate_schema(record)
        assert is_valid is False
        assert 'not in' in error_msg
    
    def test_empty_id(self):
        """Test validation fails with empty id."""
        record = {
            'id': '',
            'domain': 'healthcare',
            'text': 'Some text',
            'source': 'hospital',
        }
        is_valid, error_msg = validate_schema(record)
        assert is_valid is False
        assert 'id' in error_msg
    
    def test_empty_text(self):
        """Test validation fails with empty text."""
        record = {
            'id': 'test-001',
            'domain': 'healthcare',
            'text': '',
            'source': 'hospital',
        }
        is_valid, error_msg = validate_schema(record)
        assert is_valid is False
        assert 'text' in error_msg
    
    def test_all_supported_domains(self):
        """Test validation with all supported domains."""
        for domain in SUPPORTED_DOMAINS:
            record = {
                'id': 'test-001',
                'domain': domain,
                'text': 'Some text',
                'source': 'test',
            }
            is_valid, error_msg = validate_schema(record)
            assert is_valid is True


class TestIngest:
    """Tests for ingestion function."""
    
    def test_ingest_valid_records(self, sample_records):
        """Test ingestion of valid records."""
        valid_records, invalid_records = ingest(sample_records)
        assert len(valid_records) == len(sample_records)
        assert len(invalid_records) == 0
    
    def test_ingest_mixed_records(self, sample_records, invalid_records):
        """Test ingestion with mix of valid and invalid records."""
        mixed = sample_records + invalid_records
        valid_result, invalid_result = ingest(mixed)
        
        assert len(valid_result) == len(sample_records)
        assert len(invalid_result) == len(invalid_records)
    
    def test_ingest_all_invalid(self, invalid_records):
        """Test ingestion of all invalid records."""
        valid_records, invalid_records_result = ingest(invalid_records)
        assert len(valid_records) == 0
        assert len(invalid_records_result) == len(invalid_records)
    
    def test_ingest_empty_list(self):
        """Test ingestion of empty list."""
        valid_records, invalid_records = ingest([])
        assert len(valid_records) == 0
        assert len(invalid_records) == 0
    
    def test_invalid_record_includes_error(self, invalid_records):
        """Test that invalid records include error message."""
        _, invalid_result = ingest(invalid_records)
        assert len(invalid_result) > 0
        assert 'error' in invalid_result[0]
    
    def test_text_whitespace_normalization(self):
        """Test that text whitespace is normalized during ingestion."""
        record = {
            'id': 'test-001',
            'domain': 'healthcare',
            'text': '  Multiple   spaces   in    text  ',
            'source': 'test',
        }
        valid_records, _ = ingest([record])
        assert valid_records[0]['text'] == 'Multiple spaces in text'

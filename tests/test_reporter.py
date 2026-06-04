"""
Tests for reporting stage.
"""
import pytest
import json
import os
from app.pipeline.reporter import generate_report, save_report, load_report
from app.pipeline.ingestion import ingest
from app.pipeline.feature_extraction import extract_features_batch
from app.pipeline.classifier import Classifier


class TestGenerateReport:
    """Tests for report generation."""
    
    def test_report_structure(self, sample_records):
        """Test generated report has expected structure."""
        # Prepare data and get predictions
        valid_records, _ = ingest(sample_records)
        enriched_records = extract_features_batch(valid_records)
        
        classifier = Classifier()
        classifier.train(enriched_records)
        predictions = classifier.predict(enriched_records)
        
        # Generate report
        job_id = 'test-job-001'
        report = generate_report(job_id, predictions, len(valid_records))
        
        assert 'job_id' in report
        assert 'total_records' in report
        assert 'processed_at' in report
        assert 'accuracy_estimate' in report
        assert 'domain_breakdown' in report
        assert 'flagged_low_confidence' in report
        assert 'sample_predictions' in report
    
    def test_report_values(self, sample_records):
        """Test report values are valid."""
        # Prepare data
        valid_records, _ = ingest(sample_records)
        enriched_records = extract_features_batch(valid_records)
        
        classifier = Classifier()
        classifier.train(enriched_records)
        predictions = classifier.predict(enriched_records)
        
        # Generate report
        job_id = 'test-job-002'
        report = generate_report(job_id, predictions, len(valid_records))
        
        assert report['job_id'] == job_id
        assert report['total_records'] == len(valid_records)
        assert 0 <= report['accuracy_estimate'] <= 1
        assert isinstance(report['flagged_low_confidence'], list)
        assert len(report['sample_predictions']) <= 5
    
    def test_domain_breakdown(self, sample_records):
        """Test domain breakdown in report."""
        # Prepare data
        valid_records, _ = ingest(sample_records)
        enriched_records = extract_features_batch(valid_records)
        
        classifier = Classifier()
        classifier.train(enriched_records)
        predictions = classifier.predict(enriched_records)
        
        # Generate report
        report = generate_report('test-job-003', predictions, len(valid_records))
        
        for domain, stats in report['domain_breakdown'].items():
            assert 'count' in stats
            assert 'avg_confidence' in stats
            assert stats['count'] > 0
            assert 0 <= stats['avg_confidence'] <= 1


class TestSaveReport:
    """Tests for report saving."""
    
    def test_save_report(self, sample_records, temp_reports_dir):
        """Test report is saved to file."""
        # Prepare data
        valid_records, _ = ingest(sample_records)
        enriched_records = extract_features_batch(valid_records)
        
        classifier = Classifier()
        classifier.train(enriched_records)
        predictions = classifier.predict(enriched_records)
        
        # Generate and save report
        job_id = 'test-job-004'
        report = generate_report(job_id, predictions, len(valid_records))
        report_path = save_report(report)
        
        assert os.path.exists(report_path)
        assert job_id in report_path
    
    def test_saved_report_valid_json(self, sample_records, temp_reports_dir):
        """Test saved report is valid JSON."""
        # Prepare data
        valid_records, _ = ingest(sample_records)
        enriched_records = extract_features_batch(valid_records)
        
        classifier = Classifier()
        classifier.train(enriched_records)
        predictions = classifier.predict(enriched_records)
        
        # Generate and save
        job_id = 'test-job-005'
        report = generate_report(job_id, predictions, len(valid_records))
        report_path = save_report(report)
        
        # Load and validate
        with open(report_path, 'r') as f:
            loaded = json.load(f)
        
        assert loaded['job_id'] == job_id


class TestLoadReport:
    """Tests for report loading."""
    
    def test_load_report(self, sample_records, temp_reports_dir):
        """Test loading report from file."""
        # Prepare data and save report
        valid_records, _ = ingest(sample_records)
        enriched_records = extract_features_batch(valid_records)
        
        classifier = Classifier()
        classifier.train(enriched_records)
        predictions = classifier.predict(enriched_records)
        
        job_id = 'test-job-006'
        report = generate_report(job_id, predictions, len(valid_records))
        save_report(report)
        
        # Load
        loaded_report = load_report(job_id)
        
        assert loaded_report['job_id'] == job_id
        assert loaded_report['total_records'] == len(valid_records)
    
    def test_load_nonexistent_report(self):
        """Test loading nonexistent report raises error."""
        with pytest.raises(FileNotFoundError):
            load_report('nonexistent-job-id')

"""
Tests for Flask API routes.
"""
import pytest
import json
from app.pipeline.ingestion import ingest
from app.pipeline.feature_extraction import extract_features_batch
from app.pipeline.classifier import Classifier


@pytest.fixture
def trained_classifier(sample_records, temp_models_dir):
    """Create a trained classifier for testing."""
    valid_records, _ = ingest(sample_records)
    enriched_records = extract_features_batch(valid_records)
    
    classifier = Classifier()
    classifier.train(enriched_records)
    
    return classifier


class TestHealthRoute:
    """Tests for health check endpoint."""
    
    def test_health_check_success(self, client):
        """Test health check returns 200."""
        response = client.get('/health')
        
        assert response.status_code == 200
        data = json.loads(response.data)
        assert data['status'] == 'healthy'
        assert data['error'] is None


class TestPipelineRunRoute:
    """Tests for pipeline run endpoint."""
    
    def test_pipeline_run_valid_request(self, client, sample_records, trained_classifier):
        """Test pipeline run with valid request."""
        response = client.post(
            '/pipeline/run',
            data=json.dumps({'records': sample_records}),
            content_type='application/json',
        )
        
        assert response.status_code == 202
        data = json.loads(response.data)
        assert data['status'] == 'running'
        assert 'job_id' in data['data']
        assert 'status' in data['data']
    
    def test_pipeline_run_missing_records_key(self, client):
        """Test pipeline run fails without records key."""
        response = client.post(
            '/pipeline/run',
            data=json.dumps({}),
            content_type='application/json',
        )
        
        assert response.status_code == 400
        data = json.loads(response.data)
        assert data['status'] == 'error'
        assert 'records' in data['error'].lower()
    
    def test_pipeline_run_invalid_records_type(self, client):
        """Test pipeline run fails when records not a list."""
        response = client.post(
            '/pipeline/run',
            data=json.dumps({'records': 'not_a_list'}),
            content_type='application/json',
        )
        
        assert response.status_code == 400
        data = json.loads(response.data)
        assert data['status'] == 'error'
    
    def test_pipeline_run_empty_records(self, client):
        """Test pipeline run fails with empty records."""
        response = client.post(
            '/pipeline/run',
            data=json.dumps({'records': []}),
            content_type='application/json',
        )
        
        assert response.status_code == 400
        data = json.loads(response.data)
        assert data['status'] == 'error'


class TestPipelineStatusRoute:
    """Tests for pipeline status endpoint."""
    
    def test_pipeline_status_nonexistent_job(self, client):
        """Test status endpoint with nonexistent job ID."""
        response = client.get('/pipeline/status/nonexistent-job-id')
        
        assert response.status_code == 404
        data = json.loads(response.data)
        assert data['status'] == 'error'
        assert 'not found' in data['error'].lower()
    
    def test_pipeline_status_format(self, client, sample_records, trained_classifier):
        """Test status endpoint returns correct format."""
        # Trigger pipeline
        run_response = client.post(
            '/pipeline/run',
            data=json.dumps({'records': sample_records}),
            content_type='application/json',
        )
        
        job_id = json.loads(run_response.data)['data']['job_id']
        
        # Check status
        status_response = client.get(f'/pipeline/status/{job_id}')
        
        assert status_response.status_code == 200
        data = json.loads(status_response.data)
        assert 'data' in data
        assert 'job_id' in data['data']
        assert 'status' in data['data']
        assert 'total_records' in data['data']

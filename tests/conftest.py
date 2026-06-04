"""
Pytest configuration and shared fixtures.
"""
import pytest
import json
import os
import tempfile
from app import create_app
from app.models import PipelineJob


@pytest.fixture
def app():
    """Create Flask app for testing."""
    app = create_app(config_name='testing')
    app.config['TESTING'] = True
    return app


@pytest.fixture
def client(app):
    """Create Flask test client."""
    return app.test_client()


@pytest.fixture
def db_session(app):
    """Create database session for testing."""
    with app.app_context():
        db_session = app.db_session_factory()
        yield db_session
        db_session.close()


@pytest.fixture
def sample_records():
    """Create sample records for testing."""
    return [
        {
            'id': 'test-001',
            'domain': 'healthcare',
            'text': 'Patient presents with acute myocardial infarction. Electrocardiogram shows ST-segment elevation.',
            'source': 'test_data',
        },
        {
            'id': 'test-002',
            'domain': 'finance',
            'text': 'Q3 earnings report shows net income increase of 12% compared to prior year. Revenue reached $2.3 billion.',
            'source': 'test_data',
        },
        {
            'id': 'test-003',
            'domain': 'legal',
            'text': 'Contract interpretation dispute regarding force majeure clause. Court ruled narrow interpretation applies.',
            'source': 'test_data',
        },
        {
            'id': 'test-004',
            'domain': 'tech',
            'text': 'Microservice architecture deployed with Docker containers orchestrated by Kubernetes.',
            'source': 'test_data',
        },
        {
            'id': 'test-005',
            'domain': 'education',
            'text': 'Student learning outcomes measured using standardized test scores. Mathematics achievement improved 15%.',
            'source': 'test_data',
        },
        {
            'id': 'test-006',
            'domain': 'retail',
            'text': 'Q3 sales increased 18% year-over-year reaching $125 million. Comparable store sales grew 8%.',
            'source': 'test_data',
        },
    ]


@pytest.fixture
def invalid_records():
    """Create invalid records for testing."""
    return [
        {
            'id': '',  # Empty id
            'domain': 'healthcare',
            'text': 'Some text',
            'source': 'test_data',
        },
        {
            'id': 'test-invalid-1',
            'domain': 'invalid_domain',  # Not in SUPPORTED_DOMAINS
            'text': 'Some text',
            'source': 'test_data',
        },
        {
            'id': 'test-invalid-2',
            'domain': 'healthcare',
            'text': '',  # Empty text
            'source': 'test_data',
        },
        {
            'id': 'test-invalid-3',
            # Missing 'domain' field
            'text': 'Some text',
            'source': 'test_data',
        },
    ]


@pytest.fixture
def temp_models_dir(tmp_path):
    """Create temporary directory for model storage."""
    models_dir = tmp_path / 'models_store'
    models_dir.mkdir()
    
    # Patch the MODELS_STORE path
    import app.pipeline.classifier as classifier_module
    original_path = classifier_module.MODELS_STORE
    classifier_module.MODELS_STORE = str(models_dir)
    classifier_module.MODEL_PATH = str(models_dir / 'classifier.pkl')
    
    yield models_dir
    
    # Restore original path
    classifier_module.MODELS_STORE = original_path
    classifier_module.MODEL_PATH = os.path.join(original_path, 'classifier.pkl')


@pytest.fixture
def temp_reports_dir(tmp_path):
    """Create temporary directory for report storage."""
    reports_dir = tmp_path / 'reports'
    reports_dir.mkdir()
    
    # Patch the REPORTS_DIR path
    import app.pipeline.reporter as reporter_module
    original_path = reporter_module.REPORTS_DIR
    reporter_module.REPORTS_DIR = str(reports_dir)
    
    yield reports_dir
    
    # Restore original path
    reporter_module.REPORTS_DIR = original_path

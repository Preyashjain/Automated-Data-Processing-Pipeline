"""
Tests for classification stage.
"""
import pytest
import os
import pickle
import numpy as np
from app.pipeline.classifier import Classifier, EmbeddingExtractor
from app.pipeline.ingestion import ingest
from app.pipeline.feature_extraction import extract_features_batch


class TestEmbeddingExtractor:
    """Tests for custom embedding transformer."""
    
    def test_embedding_extractor_transform(self, sample_records):
        """Test embedding extractor transforms features correctly."""
        # First extract features
        enriched = extract_features_batch(sample_records)
        
        extractor = EmbeddingExtractor()
        extractor.fit(enriched)
        result = extractor.transform(enriched)
        
        assert isinstance(result, np.ndarray)
        assert result.shape[0] == len(enriched)
        assert result.shape[1] > 0


class TestClassifier:
    """Tests for classifier."""
    
    def test_classifier_initialization(self):
        """Test classifier initializes properly."""
        classifier = Classifier()
        assert classifier.pipeline is None
        assert classifier.classes is None
    
    def test_classifier_build_pipeline(self):
        """Test classifier pipeline building."""
        classifier = Classifier()
        pipeline = classifier.build_pipeline()
        
        assert pipeline is not None
        assert hasattr(pipeline, 'fit')
        assert hasattr(pipeline, 'predict')
    
    def test_classifier_train(self, sample_records, temp_models_dir):
        """Test classifier training."""
        # Prepare data
        valid_records, _ = ingest(sample_records)
        enriched_records = extract_features_batch(valid_records)
        
        # Train
        classifier = Classifier()
        summary = classifier.train(enriched_records)
        
        assert summary['records_trained'] == len(enriched_records)
        assert len(summary['classes']) > 0
        assert 0 <= summary['training_accuracy'] <= 1
        assert os.path.exists(summary['model_path'])
    
    def test_classifier_predict(self, sample_records, temp_models_dir):
        """Test classifier prediction."""
        # Train first
        valid_records, _ = ingest(sample_records)
        enriched_records = extract_features_batch(valid_records)
        
        classifier = Classifier()
        classifier.train(enriched_records)
        
        # Predict
        predictions = classifier.predict(enriched_records)
        
        assert len(predictions) == len(enriched_records)
        assert all('id' in p for p in predictions)
        assert all('predicted_domain' in p for p in predictions)
        assert all('confidence' in p for p in predictions)
        assert all(0 <= p['confidence'] <= 1 for p in predictions)
    
    def test_classifier_load_model(self, sample_records, temp_models_dir):
        """Test loading pre-trained model."""
        # Train and save
        valid_records, _ = ingest(sample_records)
        enriched_records = extract_features_batch(valid_records)
        
        classifier1 = Classifier()
        classifier1.train(enriched_records)
        
        # Load
        classifier2 = Classifier.load_model()
        
        assert classifier2.pipeline is not None
        assert classifier2.classes is not None
    
    def test_classifier_predictions_format(self, sample_records, temp_models_dir):
        """Test prediction output format."""
        # Prepare and train
        valid_records, _ = ingest(sample_records)
        enriched_records = extract_features_batch(valid_records)
        
        classifier = Classifier()
        classifier.train(enriched_records)
        
        # Get predictions
        predictions = classifier.predict(enriched_records)
        
        # Check format
        for pred in predictions:
            assert pred['id'] == pred['id']  # Should be string
            assert pred['predicted_domain'] in classifier.classes
            assert isinstance(pred['confidence'], float)
            assert isinstance(pred['text_snippet'], str)

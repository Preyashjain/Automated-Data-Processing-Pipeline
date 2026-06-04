"""
Tests for feature extraction stage.
"""
import pytest
import numpy as np
from app.pipeline.feature_extraction import (
    extract_entities,
    extract_pos_distribution,
    extract_sentence_stats,
    extract_embeddings,
    extract_features,
    extract_features_batch,
)


class TestExtractEntities:
    """Tests for entity extraction."""
    
    def test_extract_entities(self):
        """Test entity extraction returns expected structure."""
        text = "John Smith works at Google in New York."
        entities = extract_entities(text)
        
        assert isinstance(entities, list)
        assert len(entities) > 0
        assert all('text' in e and 'label' in e for e in entities)
    
    def test_extract_entities_empty_text(self):
        """Test entity extraction on empty text."""
        entities = extract_entities("")
        assert isinstance(entities, list)
        # Empty text should return empty or minimal entities
        assert len(entities) >= 0


class TestExtractPOSDistribution:
    """Tests for POS tag distribution extraction."""
    
    def test_pos_distribution_structure(self):
        """Test POS distribution returns expected keys."""
        text = "The quick brown fox jumps over the lazy dog."
        pos_dist = extract_pos_distribution(text)
        
        assert isinstance(pos_dist, dict)
        assert set(pos_dist.keys()) == {'noun', 'verb', 'adj', 'other'}
        assert all(isinstance(v, int) for v in pos_dist.values())
    
    def test_pos_distribution_values_positive(self):
        """Test POS distribution contains non-negative values."""
        text = "The quick brown fox jumps over the lazy dog."
        pos_dist = extract_pos_distribution(text)
        
        assert all(v >= 0 for v in pos_dist.values())
        assert sum(pos_dist.values()) > 0


class TestExtractSentenceStats:
    """Tests for sentence statistics extraction."""
    
    def test_sentence_stats_structure(self):
        """Test sentence stats returns expected keys."""
        text = "First sentence. Second sentence. Third sentence."
        stats = extract_sentence_stats(text)
        
        assert isinstance(stats, dict)
        assert 'sentence_count' in stats
        assert 'avg_sentence_length' in stats
    
    def test_sentence_stats_values(self):
        """Test sentence stats values are valid."""
        text = "First sentence. Second sentence. Third sentence."
        stats = extract_sentence_stats(text)
        
        assert stats['sentence_count'] >= 0
        assert stats['avg_sentence_length'] >= 0
        assert isinstance(stats['sentence_count'], int)
        assert isinstance(stats['avg_sentence_length'], float)


class TestExtractEmbeddings:
    """Tests for embedding extraction."""
    
    def test_embeddings_shape(self):
        """Test embeddings return expected shape."""
        text = "This is a test sentence for embeddings."
        embeddings = extract_embeddings(text)
        
        assert isinstance(embeddings, np.ndarray)
        assert len(embeddings.shape) == 1
        assert embeddings.shape[0] > 0
    
    def test_embeddings_values(self):
        """Test embeddings are numeric."""
        text = "This is a test sentence for embeddings."
        embeddings = extract_embeddings(text)
        
        assert np.all(np.isfinite(embeddings))


class TestExtractFeatures:
    """Tests for full feature extraction."""
    
    def test_extract_features_structure(self):
        """Test feature extraction returns expected structure."""
        record = {
            'id': 'test-001',
            'domain': 'healthcare',
            'text': 'Patient presents with acute myocardial infarction.',
            'source': 'test',
        }
        result = extract_features(record)
        
        assert 'features' in result
        assert 'entities' in result['features']
        assert 'pos_distribution' in result['features']
        assert 'sentence_stats' in result['features']
        assert 'embeddings' in result['features']
    
    def test_extract_features_preserves_record_fields(self):
        """Test that extraction preserves original record fields."""
        record = {
            'id': 'test-001',
            'domain': 'healthcare',
            'text': 'Patient presents with acute myocardial infarction.',
            'source': 'test',
        }
        result = extract_features(record)
        
        assert result['id'] == record['id']
        assert result['domain'] == record['domain']
        assert result['text'] == record['text']
        assert result['source'] == record['source']


class TestExtractFeaturesBatch:
    """Tests for batch feature extraction."""
    
    def test_extract_features_batch(self, sample_records):
        """Test batch feature extraction."""
        results = extract_features_batch(sample_records)
        
        assert len(results) == len(sample_records)
        assert all('features' in r for r in results)
    
    def test_extract_features_batch_preserves_order(self, sample_records):
        """Test that batch extraction preserves record order."""
        results = extract_features_batch(sample_records)
        
        for i, result in enumerate(results):
            assert result['id'] == sample_records[i]['id']

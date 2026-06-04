"""
Feature extraction stage: extracts features using spaCy and HuggingFace.
"""
from typing import List, Dict, Any
import numpy as np
import spacy
from sentence_transformers import SentenceTransformer
from app.utils.logger import setup_logger

logger = setup_logger(__name__)

# Load models
try:
    NLP = spacy.load('en_core_web_sm')
except OSError:
    logger.error("spaCy model not found. Run: python -m spacy download en_core_web_sm")
    raise

try:
    EMBEDDING_MODEL = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
except Exception as e:
    logger.error(f"Failed to load sentence-transformers model: {e}")
    raise


def extract_entities(text: str) -> List[Dict[str, str]]:
    """
    Extract named entities from text using spaCy.
    
    Args:
        text: Input text.
        
    Returns:
        List of {text, label} dicts.
    """
    doc = NLP(text)
    entities = [{'text': ent.text, 'label': ent.label_} for ent in doc.ents]
    return entities


def extract_pos_distribution(text: str) -> Dict[str, int]:
    """
    Extract POS tag distribution from text.
    
    Args:
        text: Input text.
        
    Returns:
        Dict with noun, verb, adj, other counts.
    """
    doc = NLP(text)
    pos_dist = {'noun': 0, 'verb': 0, 'adj': 0, 'other': 0}
    
    for token in doc:
        if token.pos_ == 'NOUN':
            pos_dist['noun'] += 1
        elif token.pos_ == 'VERB':
            pos_dist['verb'] += 1
        elif token.pos_ == 'ADJ':
            pos_dist['adj'] += 1
        else:
            pos_dist['other'] += 1
    
    return pos_dist


def extract_sentence_stats(text: str) -> Dict[str, float]:
    """
    Extract sentence count and average sentence length.
    
    Args:
        text: Input text.
        
    Returns:
        Dict with sentence_count and avg_sentence_length.
    """
    doc = NLP(text)
    sentences = list(doc.sents)
    sentence_count = len(sentences)
    avg_length = np.mean([len(sent) for sent in sentences]) if sentences else 0.0
    
    return {
        'sentence_count': sentence_count,
        'avg_sentence_length': float(avg_length),
    }


def extract_embeddings(text: str) -> np.ndarray:
    """
    Extract sentence embeddings using HuggingFace.
    
    Args:
        text: Input text.
        
    Returns:
        Flat numpy array of embeddings.
    """
    embedding = EMBEDDING_MODEL.encode(text, convert_to_numpy=True)
    return embedding.flatten()


def extract_features(record: dict) -> dict:
    """
    Extract all features from a record.
    
    Args:
        record: Record with 'id', 'text', 'domain', 'source'.
        
    Returns:
        Record with added 'features' dict.
    """
    text = record['text']
    
    features = {
        'entities': extract_entities(text),
        'pos_distribution': extract_pos_distribution(text),
        'sentence_stats': extract_sentence_stats(text),
        'embeddings': extract_embeddings(text).tolist(),  # Convert to list for JSON serialization
    }
    
    enriched_record = record.copy()
    enriched_record['features'] = features
    
    return enriched_record


def extract_features_batch(records: List[dict]) -> List[dict]:
    """
    Extract features from a batch of records.
    
    Args:
        records: List of records.
        
    Returns:
        List of records with extracted features.
    """
    enriched_records = []
    
    for idx, record in enumerate(records):
        try:
            enriched_record = extract_features(record)
            enriched_records.append(enriched_record)
            logger.debug(f"Feature extraction completed for record {idx} (id: {record['id']})")
        except Exception as e:
            logger.error(
                f"Feature extraction failed for record {idx} (id: {record['id']}): {str(e)}"
            )
            raise
    
    logger.info(f"Feature extraction completed for {len(enriched_records)} records")
    return enriched_records

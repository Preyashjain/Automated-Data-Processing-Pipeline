"""
Classification stage: uses Scikit-learn to classify documents.
"""
from typing import List, Dict, Tuple, Any
import os
import pickle
import numpy as np
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from app.utils.logger import setup_logger

logger = setup_logger(__name__)

MODELS_STORE = 'models_store'
MODEL_PATH = os.path.join(MODELS_STORE, 'classifier.pkl')


class EmbeddingExtractor:
    """Custom transformer to extract embeddings from feature dicts."""
    
    def fit(self, X: List[dict], y: Any = None) -> 'EmbeddingExtractor':
        """Fit method (no-op for transformer)."""
        return self
    
    def transform(self, X: List[dict]) -> np.ndarray:
        """
        Extract embeddings from records.
        
        Args:
            X: List of records with 'features' dicts.
            
        Returns:
            2D numpy array of embeddings.
        """
        embeddings = []
        for record in X:
            if 'features' in record and 'embeddings' in record['features']:
                embeddings.append(record['features']['embeddings'])
            else:
                raise ValueError(f"Record {record.get('id', '?')} missing embeddings")
        return np.array(embeddings)


class Classifier:
    """Wrapper for the scikit-learn classification pipeline."""
    
    def __init__(self):
        """Initialize classifier."""
        self.pipeline = None
        self.classes = None
    
    def build_pipeline(self) -> Pipeline:
        """
        Build the classification pipeline.
        
        Returns:
            Configured scikit-learn Pipeline.
        """
        # Feature union: embeddings + TF-IDF
        feature_union = FeatureUnion([
            ('embeddings', EmbeddingExtractor()),
            ('tfidf', TfidfVectorizer(max_features=100, stop_words='english')),
        ])
        
        # Full pipeline: features -> scaler -> logistic regression
        pipeline = Pipeline([
            ('features', feature_union),
            ('scaler', StandardScaler(with_mean=False)),  # sparse matrix compatible
            ('classifier', LogisticRegression(max_iter=1000, random_state=42)),
        ])
        
        return pipeline
    
    def train(self, records: List[dict]) -> Dict[str, Any]:
        """
        Train the classifier on labelled records.
        
        Args:
            records: List of records with 'text', 'domain', and extracted 'features'.
            
        Returns:
            Training summary dict.
        """
        logger.info(f"Training classifier on {len(records)} records")
        
        # Extract texts and labels
        X = records
        y = [record['domain'] for record in records]
        self.classes = list(set(y))
        
        # Build and train pipeline
        self.pipeline = self.build_pipeline()
        self.pipeline.fit(X, y)
        
        # Save model
        os.makedirs(MODELS_STORE, exist_ok=True)
        with open(MODEL_PATH, 'wb') as f:
            pickle.dump(self.pipeline, f)
        
        logger.info(f"Classifier trained and saved to {MODEL_PATH}")
        
        # Evaluate on training data (for reference)
        train_score = self.pipeline.score(X, y)
        logger.info(f"Training accuracy: {train_score:.4f}")
        
        return {
            'records_trained': len(records),
            'classes': self.classes,
            'training_accuracy': float(train_score),
            'model_path': MODEL_PATH,
        }
    
    def predict(self, records: List[dict]) -> List[Dict[str, Any]]:
        """
        Predict domain labels for records.
        
        Args:
            records: List of records with extracted 'features'.
            
        Returns:
            List of predictions with format:
            {id, predicted_domain, confidence, text_snippet}
        """
        if self.pipeline is None:
            # Load pre-trained model
            if not os.path.exists(MODEL_PATH):
                raise FileNotFoundError(f"Trained model not found at {MODEL_PATH}")
            
            with open(MODEL_PATH, 'rb') as f:
                self.pipeline = pickle.load(f)
            logger.info(f"Loaded pre-trained model from {MODEL_PATH}")
        
        predictions = []
        
        # Get predicted labels and probabilities
        predicted_labels = self.pipeline.predict(records)
        predicted_probs = self.pipeline.predict_proba(records)
        
        for idx, record in enumerate(records):
            pred_label = predicted_labels[idx]
            pred_probs = predicted_probs[idx]
            
            # Get confidence for predicted label
            label_idx = list(self.pipeline.classes_).index(pred_label)
            confidence = float(pred_probs[label_idx])
            
            # Create text snippet (first 100 chars)
            text = record.get('text', '')
            snippet = (text[:100] + '...') if len(text) > 100 else text
            
            predictions.append({
                'id': record['id'],
                'predicted_domain': pred_label,
                'confidence': confidence,
                'text_snippet': snippet,
                'source': record.get('source', ''),
            })
        
        logger.info(f"Predictions generated for {len(records)} records")
        return predictions
    
    @staticmethod
    def load_model() -> 'Classifier':
        """
        Load a pre-trained classifier.
        
        Returns:
            Classifier instance with loaded model.
        """
        classifier = Classifier()
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model not found at {MODEL_PATH}")
        
        with open(MODEL_PATH, 'rb') as f:
            classifier.pipeline = pickle.load(f)
        
        # Extract classes from the trained classifier
        classifier.classes = list(classifier.pipeline.named_steps['classifier'].classes_)
        
        logger.info(f"Loaded classifier from {MODEL_PATH}")
        return classifier

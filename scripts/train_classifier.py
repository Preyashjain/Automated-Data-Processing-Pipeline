#!/usr/bin/env python
"""
Standalone training script for the domain classifier.

Loads sample data from all 6 domains, trains the Scikit-learn pipeline,
evaluates with cross-validation, and saves the model.
"""
import json
import os
import glob
from typing import List, Tuple
from sklearn.model_selection import cross_val_score
from app.pipeline.ingestion import ingest
from app.pipeline.feature_extraction import extract_features_batch
from app.pipeline.classifier import Classifier
from app.utils.logger import setup_logger

logger = setup_logger(__name__)


def load_sample_data() -> List[dict]:
    """
    Load all sample input files.
    
    Returns:
        List of all records from all domain files.
    """
    records = []
    data_dir = 'data/sample_inputs'
    
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Sample data directory not found: {data_dir}")
    
    json_files = sorted(glob.glob(os.path.join(data_dir, 'domain_*.json')))
    
    if not json_files:
        raise FileNotFoundError(f"No sample data files found in {data_dir}")
    
    for json_file in json_files:
        logger.info(f"Loading {json_file}")
        with open(json_file, 'r') as f:
            domain_records = json.load(f)
            records.extend(domain_records)
            logger.info(f"  Loaded {len(domain_records)} records")
    
    logger.info(f"Total records loaded: {len(records)}")
    return records


def main():
    """Main training pipeline."""
    logger.info("Starting classifier training")
    
    # Load sample data
    raw_records = load_sample_data()
    logger.info(f"Loaded {len(raw_records)} records from sample data")
    
    # Ingest and validate
    valid_records, invalid_records = ingest(raw_records)
    logger.info(f"Ingestion: {len(valid_records)} valid, {len(invalid_records)} invalid")
    
    if not valid_records:
        raise ValueError("No valid records after ingestion")
    
    # Extract features
    logger.info("Extracting features...")
    enriched_records = extract_features_batch(valid_records)
    logger.info(f"Feature extraction complete for {len(enriched_records)} records")
    
    # Train classifier
    logger.info("Training classifier...")
    classifier = Classifier()
    training_summary = classifier.train(enriched_records)
    logger.info(f"Training summary: {training_summary}")
    
    # Cross-validation evaluation
    logger.info("Running 5-fold cross-validation...")
    cv_scores = cross_val_score(
        classifier.pipeline,
        enriched_records,
        [r['domain'] for r in enriched_records],
        cv=5,
        scoring='accuracy',
    )
    
    logger.info(f"Cross-validation scores: {cv_scores}")
    logger.info(f"Mean CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    
    # Print summary
    print("\n" + "="*60)
    print("CLASSIFIER TRAINING SUMMARY")
    print("="*60)
    print(f"Total records: {len(enriched_records)}")
    print(f"Domains: {classifier.classes}")
    print(f"Training accuracy: {training_summary['training_accuracy']:.4f}")
    print(f"\nCross-validation results (5-fold):")
    for i, score in enumerate(cv_scores, 1):
        print(f"  Fold {i}: {score:.4f}")
    print(f"  Mean: {cv_scores.mean():.4f}")
    print(f"  Std Dev: {cv_scores.std():.4f}")
    print(f"\nModel saved to: {training_summary['model_path']}")
    print("="*60 + "\n")
    
    logger.info("Classifier training complete")


if __name__ == '__main__':
    main()

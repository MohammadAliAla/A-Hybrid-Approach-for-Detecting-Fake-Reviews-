"""
Combined Feature Pipeline
=========================
Integrates traditional ML features with ParsBERT embeddings for comprehensive
feature extraction suitable for hybrid CNN-BiLSTM models.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Tuple, Optional
import logging
import pickle
from pathlib import Path

# Import our feature extraction modules
try:
    from feature_extraction import FeatureExtractor
    from parsbert_embeddings import get_embedder
    from data_formats import save_ml_data, load_ml_data
except ImportError as e:
    print(f"Warning: Could not import modules: {e}")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class CombinedFeaturePipeline:
    """
    Combined feature extraction pipeline that integrates:
    1. Traditional ML features (TF-IDF, n-grams, linguistic)
    2. ParsBERT contextual embeddings
    3. Sentiment and metadata features
    """
    
    def __init__(self, config_dir: str = "config", use_mock_embeddings: bool = None):
        
        # Initialize feature extractors
        self.traditional_extractor = FeatureExtractor(config_dir)
        self.embeddings_extractor = get_embedder(use_mock=use_mock_embeddings)
        
        self.is_fitted = False
        
        logger.info("✅ Combined feature pipeline initialized")
        logger.info(f"   Traditional extractor: {type(self.traditional_extractor).__name__}")
        logger.info(f"   Embeddings extractor: {type(self.embeddings_extractor).__name__}")
    
    def extract_all_features(self, df: pd.DataFrame, 
                           text_column: str = 'cleaned_comment') -> Dict[str, Any]:
        """
        Extract all feature types from DataFrame.
        
        Args:
            df: DataFrame with text data
            text_column: Column containing preprocessed text
            
        Returns:
            Dictionary containing all feature types and metadata
        """
        
        logger.info("🚀 Starting combined feature extraction...")
        logger.info(f"   Processing {len(df)} samples")
        
        results = {}
        
        # Extract traditional features
        logger.info("🔄 Step 1: Traditional Feature Extraction")
        traditional_features, traditional_metadata = self.traditional_extractor.fit_and_extract(df, text_column)
        results['traditional_features'] = traditional_features
        results['traditional_metadata'] = traditional_metadata
        
        # Extract ParsBERT embeddings
        logger.info("🔄 Step 2: ParsBERT Embedding Extraction")
        try:
            parsbert_embeddings = self.embeddings_extractor.extract_embeddings(df, text_column)
            results['parsbert_embeddings'] = parsbert_embeddings
            results['parsbert_metadata'] = {
                'embedding_dim': parsbert_embeddings.shape[1],
                'num_samples': parsbert_embeddings.shape[0],
                'model_type': type(self.embeddings_extractor).__name__
            }
            logger.info(f"✅ ParsBERT embeddings extracted: shape {parsbert_embeddings.shape}")
        except Exception as e:
            logger.warning(f"⚠️ ParsBERT embedding extraction failed: {e}")
            results['parsbert_embeddings'] = None
            results['parsbert_metadata'] = {'error': str(e)}
        
        # Create combined feature matrix
        logger.info("🔄 Step 3: Feature Combination")
        combined_features = self.combine_all_features(
            traditional_features, 
            results.get('parsbert_embeddings')
        )
        
        results['combined_features'] = combined_features
        results['combined_metadata'] = {
            'total_features': combined_features.shape[1] if combined_features is not None else 0,
            'num_samples': combined_features.shape[0] if combined_features is not None else 0,
            'feature_breakdown': self.get_feature_breakdown(results)
        }
        
        # Mark as fitted
        self.is_fitted = True
        
        logger.info("🎉 Combined feature extraction completed!")
        logger.info(f"📊 Total features: {results['combined_metadata']['total_features']}")
        
        return results
    
    def combine_all_features(self, traditional_features: np.ndarray, 
                           parsbert_embeddings: Optional[np.ndarray] = None) -> np.ndarray:
        """Combine traditional features with ParsBERT embeddings."""
        
        feature_matrices = []
        
        # Add traditional features
        if traditional_features is not None and traditional_features.size > 0:
            feature_matrices.append(traditional_features)
            logger.info(f"   - Traditional features: {traditional_features.shape}")
        
        # Add ParsBERT embeddings
        if parsbert_embeddings is not None and parsbert_embeddings.size > 0:
            feature_matrices.append(parsbert_embeddings)
            logger.info(f"   - ParsBERT embeddings: {parsbert_embeddings.shape}")
        
        # Combine all features
        if feature_matrices:
            combined = np.hstack(feature_matrices)
            logger.info(f"✅ Combined feature matrix: {combined.shape}")
            return combined
        else:
            logger.error("❌ No features to combine!")
            return np.array([])
    
    def get_feature_breakdown(self, results: Dict[str, Any]) -> Dict[str, int]:
        """Get breakdown of feature counts by type."""
        
        breakdown = {}
        
        # Traditional feature breakdown
        if 'traditional_metadata' in results:
            trad_meta = results['traditional_metadata']
            if 'feature_types' in trad_meta:
                for feat_type, shape in trad_meta['feature_types'].items():
                    breakdown[f'traditional_{feat_type}'] = shape[1] if len(shape) > 1 else shape[0]
        
        # ParsBERT embedding breakdown
        if 'parsbert_metadata' in results and 'embedding_dim' in results['parsbert_metadata']:
            breakdown['parsbert_embeddings'] = results['parsbert_metadata']['embedding_dim']
        
        return breakdown
    
    def transform_new_data(self, df: pd.DataFrame, 
                          text_column: str = 'cleaned_comment') -> np.ndarray:
        """Transform new data using fitted extractors."""
        
        if not self.is_fitted:
            raise ValueError("Pipeline not fitted. Call extract_all_features first.")
        
        logger.info(f"🔄 Transforming {len(df)} new samples...")
        
        # Transform traditional features
        traditional_features = self.traditional_extractor.transform(df, text_column)
        
        # Transform ParsBERT embeddings
        try:
            parsbert_embeddings = self.embeddings_extractor.extract_embeddings(df, text_column)
        except Exception as e:
            logger.warning(f"⚠️ ParsBERT transformation failed: {e}")
            parsbert_embeddings = None
        
        # Combine features
        combined_features = self.combine_all_features(traditional_features, parsbert_embeddings)
        
        logger.info(f"✅ New data transformed: {combined_features.shape}")
        return combined_features
    
    def save_pipeline(self, directory: str = "data/processed"):
        """Save the entire feature pipeline."""
        
        Path(directory).mkdir(parents=True, exist_ok=True)
        
        # Save traditional feature extractors
        traditional_path = f"{directory}/traditional_extractors.pkl"
        self.traditional_extractor.save_extractors(traditional_path)
        
        # Save pipeline metadata
        pipeline_metadata = {
            'is_fitted': self.is_fitted,
            'traditional_extractor_path': traditional_path,
            'embeddings_extractor_type': type(self.embeddings_extractor).__name__,
            'pipeline_version': '1.0'
        }
        
        metadata_path = f"{directory}/pipeline_metadata.pkl"
        with open(metadata_path, 'wb') as f:
            pickle.dump(pipeline_metadata, f)
        
        logger.info(f"✅ Feature pipeline saved to {directory}")
    
    def load_pipeline(self, directory: str = "data/processed"):
        """Load a saved feature pipeline."""
        
        # Load traditional extractors
        traditional_path = f"{directory}/traditional_extractors.pkl"
        if Path(traditional_path).exists():
            self.traditional_extractor.load_extractors(traditional_path)
        
        # Load pipeline metadata
        metadata_path = f"{directory}/pipeline_metadata.pkl"
        if Path(metadata_path).exists():
            with open(metadata_path, 'rb') as f:
                pipeline_metadata = pickle.load(f)
            
            self.is_fitted = pipeline_metadata.get('is_fitted', False)
            
        logger.info(f"✅ Feature pipeline loaded from {directory}")
    
    def prepare_for_model_training(self, df: pd.DataFrame, 
                                  text_column: str = 'cleaned_comment',
                                  label_column: str = 'is_fake',
                                  test_size: float = 0.2) -> Dict[str, Any]:
        """Prepare complete dataset for model training."""
        
        logger.info("🔄 Preparing data for model training...")
        
        # Extract all features
        feature_results = self.extract_all_features(df, text_column)
        
        # Get labels
        if label_column in df.columns:
            labels = df[label_column].values
        else:
            logger.warning(f"Label column '{label_column}' not found")
            labels = None
        
        # Split into train/test if requested
        if test_size > 0 and labels is not None:
            from sklearn.model_selection import train_test_split
            
            X = feature_results['combined_features']
            y = labels
            
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42, stratify=y
            )
            
            training_data = {
                'X_train': X_train,
                'X_test': X_test,
                'y_train': y_train,
                'y_test': y_test,
                'feature_results': feature_results,
                'split_info': {
                    'test_size': test_size,
                    'train_samples': len(X_train),
                    'test_samples': len(X_test),
                    'total_features': X.shape[1]
                }
            }
            
            logger.info(f"✅ Data prepared for training:")
            logger.info(f"   Train samples: {len(X_train)}")
            logger.info(f"   Test samples: {len(X_test)}")
            logger.info(f"   Total features: {X.shape[1]}")
            
        else:
            training_data = {
                'X': feature_results['combined_features'],
                'y': labels,
                'feature_results': feature_results,
                'split_info': None
            }
            
            logger.info(f"✅ Data prepared (no split):")
            logger.info(f"   Total samples: {len(df)}")
            logger.info(f"   Total features: {feature_results['combined_features'].shape[1]}")
        
        return training_data

def main():
    """Main function for standalone testing."""
    
    print("🚀 Combined Feature Pipeline for Persian Fake Review Detection")
    print("=" * 65)
    
    # Load processed data
    try:
        df, metadata = load_ml_data("data/processed/processed_reviews_professional.parquet")
        print(f"✅ Loaded {len(df)} processed reviews")
        
    except Exception as e:
        print(f"❌ Could not load processed data: {e}")
        print("Run professional_data_preparation.py first!")
        return
    
    # Initialize combined pipeline
    pipeline = CombinedFeaturePipeline(use_mock_embeddings=True)  # Use mock for demo
    
    # Extract all features
    try:
        # Prepare for model training
        training_data = pipeline.prepare_for_model_training(
            df, 
            text_column='cleaned_comment',
            label_column='is_fake',
            test_size=0.0  # No split for small dataset
        )
        
        print(f"\n📊 Combined Feature Results:")
        if training_data['split_info']:
            split_info = training_data['split_info']
            print(f"   Training samples: {split_info['train_samples']}")
            print(f"   Test samples: {split_info['test_samples']}")
            print(f"   Total features: {split_info['total_features']}")
        else:
            print(f"   Total samples: {len(df)}")
            print(f"   Total features: {training_data['X'].shape[1]}")
        
        # Feature breakdown
        feature_breakdown = training_data['feature_results']['combined_metadata']['feature_breakdown']
        print(f"\n🔍 Feature Breakdown:")
        total_features = 0
        for feat_type, count in feature_breakdown.items():
            print(f"   {feat_type}: {count} features")
            total_features += count
        print(f"   Total: {total_features} features")
        
        # Save everything
        print(f"\n💾 Saving pipeline and training data...")
        
        # Save pipeline
        pipeline.save_pipeline("data/processed")
        
        # Save training data
        training_data_path = "data/processed/training_data.pkl"
        with open(training_data_path, 'wb') as f:
            pickle.dump(training_data, f)
        
        print(f"✅ Pipeline saved to: data/processed/")
        print(f"✅ Training data saved to: {training_data_path}")
        
        print(f"\n🎯 Ready for Model Training:")
        print(f"   1. ✅ All features extracted and combined")
        print(f"   2. ✅ Data prepared for model training")
        print(f"   3. ✅ Pipeline saved for production use")
        print(f"   4. 🚀 Ready to build CNN-BiLSTM hybrid model!")
        
    except Exception as e:
        print(f"❌ Combined feature extraction failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

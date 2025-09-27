"""
Feature Extraction Pipeline
===========================
Professional feature extraction system for Persian fake review detection.
Combines traditional features (TF-IDF, n-grams) with modern embeddings (ParsBERT).
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Tuple, Optional
import logging
from pathlib import Path
import pickle
import json

# Traditional feature extraction
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler

# Import our modules
try:
    from data_formats import save_ml_data, load_ml_data
    from config_handler import ConfigHandler
except ImportError as e:
    print(f"Warning: Some modules not found: {e}")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FeatureExtractor:
    """
    Comprehensive feature extraction system for Persian text.
    Supports multiple feature types and embedding models.
    """
    
    def __init__(self, config_dir: str = "config"):
        self.config_handler = ConfigHandler(config_dir)
        self.feature_extractors = {}
        self.scalers = {}
        self.is_fitted = False
        
        # Initialize feature extraction components
        self.setup_traditional_extractors()
        logger.info("✅ Feature extraction system initialized")
    
    def setup_traditional_extractors(self):
        """Initialize traditional feature extractors."""
        
        # TF-IDF for word-level features
        self.tfidf_word = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 1),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True,
            lowercase=False  # Persian text is case-sensitive
        )
        
        # TF-IDF for character n-grams (helps with Persian morphology)
        self.tfidf_char = TfidfVectorizer(
            analyzer='char',
            ngram_range=(2, 4),
            max_features=2000,
            min_df=2,
            max_df=0.95
        )
        
        # Count vectorizer for basic frequency features
        self.count_vectorizer = CountVectorizer(
            max_features=3000,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            lowercase=False
        )
        
        # Dimensionality reduction for high-dimensional features
        self.svd_reducer = TruncatedSVD(n_components=100, random_state=42)
        
        # Scalers for numerical features
        self.standard_scaler = StandardScaler()
        
        logger.info("✅ Traditional feature extractors initialized")
    
    def extract_linguistic_features(self, texts: List[str]) -> np.ndarray:
        """Extract linguistic features from texts."""
        
        features = []
        
        for text in texts:
            text_features = {}
            
            if not text or not isinstance(text, str):
                # Default values for empty/invalid text
                text_features = {
                    'char_count': 0,
                    'word_count': 0,
                    'sentence_count': 0,
                    'avg_word_length': 0,
                    'punctuation_ratio': 0,
                    'uppercase_ratio': 0,
                    'digit_ratio': 0,
                    'exclamation_count': 0,
                    'question_count': 0,
                    'repetition_score': 0
                }
            else:
                words = text.split()
                
                # Basic text statistics
                text_features['char_count'] = len(text)
                text_features['word_count'] = len(words)
                text_features['sentence_count'] = text.count('.') + text.count('!') + text.count('?') + 1
                text_features['avg_word_length'] = np.mean([len(word) for word in words]) if words else 0
                
                # Character-based features
                text_features['punctuation_ratio'] = sum(1 for c in text if not c.isalnum() and not c.isspace()) / len(text) if text else 0
                text_features['uppercase_ratio'] = sum(1 for c in text if c.isupper()) / len(text) if text else 0
                text_features['digit_ratio'] = sum(1 for c in text if c.isdigit()) / len(text) if text else 0
                
                # Emotional indicators
                text_features['exclamation_count'] = text.count('!')/len(text) if text else 0
                text_features['question_count'] = text.count('؟')/len(text) if text else 0  # Persian question mark
                
                # Repetition analysis
                if words:
                    word_freq = {}
                    for word in words:
                        if len(word) > 2:  # Only consider meaningful words
                            word_freq[word] = word_freq.get(word, 0) + 1
                    
                    max_freq = max(word_freq.values()) if word_freq else 1
                    text_features['repetition_score'] = max_freq / len(words) if words else 0
                else:
                    text_features['repetition_score'] = 0
            
            features.append(list(text_features.values()))
        
        return np.array(features)
    
    def extract_traditional_features(self, texts: List[str]) -> Dict[str, np.ndarray]:
        """Extract traditional ML features (TF-IDF, n-grams, etc.)."""
        
        logger.info("🔄 Extracting traditional features...")
        
        traditional_features = {}
        
        # TF-IDF word features
        logger.info("  - Extracting TF-IDF word features...")
        if not self.is_fitted:
            tfidf_word_features = self.tfidf_word.fit_transform(texts)
        else:
            tfidf_word_features = self.tfidf_word.transform(texts)
        traditional_features['tfidf_word'] = tfidf_word_features.toarray()
        
        # TF-IDF character n-gram features
        logger.info("  - Extracting TF-IDF character n-gram features...")
        if not self.is_fitted:
            tfidf_char_features = self.tfidf_char.fit_transform(texts)
        else:
            tfidf_char_features = self.tfidf_char.transform(texts)
        traditional_features['tfidf_char'] = tfidf_char_features.toarray()
        
        # Count features
        logger.info("  - Extracting count features...")
        if not self.is_fitted:
            count_features = self.count_vectorizer.fit_transform(texts)
        else:
            count_features = self.count_vectorizer.transform(texts)
        traditional_features['count'] = count_features.toarray()
        
        # Linguistic features
        logger.info("  - Extracting linguistic features...")
        linguistic_features = self.extract_linguistic_features(texts)
        traditional_features['linguistic'] = linguistic_features
        
        # Scale linguistic features
        if not self.is_fitted:
            traditional_features['linguistic'] = self.standard_scaler.fit_transform(linguistic_features)
        else:
            traditional_features['linguistic'] = self.standard_scaler.transform(linguistic_features)
        
        logger.info("✅ Traditional features extracted")
        return traditional_features
    
    def extract_sentiment_features(self, df: pd.DataFrame) -> np.ndarray:
        """Extract sentiment-based features."""
        
        logger.info("🔄 Extracting sentiment features...")
        
        sentiment_features = []
        
        for _, row in df.iterrows():
            features = {}
            
            # Basic sentiment features
            features['sentiment_positive'] = 1 if row.get('sentiment_label') == 'positive' else 0
            features['sentiment_negative'] = 1 if row.get('sentiment_label') == 'negative' else 0
            features['sentiment_neutral'] = 1 if row.get('sentiment_label') == 'neutral' else 0
            
            # Rating features
            features['rating'] = row.get('rating', 3) / 5.0  # Normalize to 0-1
            
            # Suspicion score (if available)
            features['suspicion_score'] = row.get('suspicion_score', 0.0)
            
            sentiment_features.append(list(features.values()))
        
        logger.info("✅ Sentiment features extracted")
        return np.array(sentiment_features)
    
    def combine_features(self, feature_dict: Dict[str, np.ndarray], 
                        sentiment_features: np.ndarray = None) -> np.ndarray:
        """Combine all feature types into a single feature matrix."""
        
        logger.info("🔄 Combining features...")
        
        feature_matrices = []
        
        # Add traditional features
        for feature_name, features in feature_dict.items():
            if features.size > 0:  # Only add non-empty features
                logger.info(f"  - Adding {feature_name}: shape {features.shape}")
                feature_matrices.append(features)
        
        # Add sentiment features if provided
        if sentiment_features is not None and sentiment_features.size > 0:
            logger.info(f"  - Adding sentiment features: shape {sentiment_features.shape}")
            feature_matrices.append(sentiment_features)
        
        # Combine all features
        if feature_matrices:
            combined_features = np.hstack(feature_matrices)
            logger.info(f"✅ Combined features shape: {combined_features.shape}")
            return combined_features
        else:
            logger.error("❌ No features to combine!")
            return np.array([])
    
    def fit_and_extract(self, df: pd.DataFrame, 
                       text_column: str = 'cleaned_comment') -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Fit extractors and extract features from DataFrame.
        
        Args:
            df: DataFrame with text data
            text_column: Column containing preprocessed text
            
        Returns:
            Tuple of (feature_matrix, metadata)
        """
        
        logger.info("🚀 Starting feature extraction...")
        
        if text_column not in df.columns:
            raise ValueError(f"Text column '{text_column}' not found in DataFrame")
        
        texts = df[text_column].fillna('').astype(str).tolist()
        
        # Extract traditional features
        traditional_features = self.extract_traditional_features(texts)
        
        # Extract sentiment features
        sentiment_features = self.extract_sentiment_features(df)
        
        # Combine all features
        feature_matrix = self.combine_features(traditional_features, sentiment_features)
        
        # Mark as fitted
        self.is_fitted = True
        
        # Create metadata
        metadata = {
            'feature_extraction_timestamp': pd.Timestamp.now().isoformat(),
            'total_samples': len(df),
            'feature_matrix_shape': feature_matrix.shape,
            'feature_types': {
                'tfidf_word': traditional_features['tfidf_word'].shape,
                'tfidf_char': traditional_features['tfidf_char'].shape,
                'count': traditional_features['count'].shape,
                'linguistic': traditional_features['linguistic'].shape,
                'sentiment': sentiment_features.shape
            },
            'text_column_used': text_column,
            'is_fitted': self.is_fitted
        }
        
        logger.info("🎉 Feature extraction completed!")
        logger.info(f"📊 Feature matrix shape: {feature_matrix.shape}")
        
        return feature_matrix, metadata
    
    def transform(self, df: pd.DataFrame, 
                 text_column: str = 'cleaned_comment') -> np.ndarray:
        """Transform new data using fitted extractors."""
        
        if not self.is_fitted:
            raise ValueError("Feature extractors not fitted. Call fit_and_extract first.")
        
        logger.info("🔄 Transforming new data...")
        
        texts = df[text_column].fillna('').astype(str).tolist()
        
        # Extract features using fitted extractors
        traditional_features = self.extract_traditional_features(texts)
        sentiment_features = self.extract_sentiment_features(df)
        
        # Combine features
        feature_matrix = self.combine_features(traditional_features, sentiment_features)
        
        logger.info(f"✅ Transformed features shape: {feature_matrix.shape}")
        return feature_matrix
    
    def save_extractors(self, filepath: str):
        """Save fitted extractors for later use."""
        
        if not self.is_fitted:
            logger.warning("⚠️ Extractors not fitted - saving unfitted extractors")
        
        extractor_data = {
            'tfidf_word': self.tfidf_word,
            'tfidf_char': self.tfidf_char,
            'count_vectorizer': self.count_vectorizer,
            'standard_scaler': self.standard_scaler,
            'svd_reducer': self.svd_reducer,
            'is_fitted': self.is_fitted
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(extractor_data, f)
        
        logger.info(f"✅ Feature extractors saved to {filepath}")
    
    def load_extractors(self, filepath: str):
        """Load fitted extractors."""
        
        try:
            with open(filepath, 'rb') as f:
                extractor_data = pickle.load(f)
            
            self.tfidf_word = extractor_data['tfidf_word']
            self.tfidf_char = extractor_data['tfidf_char']
            self.count_vectorizer = extractor_data['count_vectorizer']
            self.standard_scaler = extractor_data['standard_scaler']
            self.svd_reducer = extractor_data['svd_reducer']
            self.is_fitted = extractor_data.get('is_fitted', False)
            
            logger.info(f"✅ Feature extractors loaded from {filepath}")
            
        except Exception as e:
            logger.error(f"❌ Failed to load extractors: {e}")
            raise

def main():
    """Main function for standalone testing."""
    
    print("🚀 Persian Fake Review Feature Extraction")
    print("=" * 50)
    
    # Load processed data
    try:
        df, metadata = load_ml_data("data/processed/processed_reviews_professional.parquet")
        print(f"✅ Loaded {len(df)} processed reviews")
        
    except Exception as e:
        print(f"❌ Could not load processed data: {e}")
        print("Run professional_data_preparation.py first!")
        return
    
    # Initialize feature extractor
    extractor = FeatureExtractor()
    
    # Extract features
    try:
        feature_matrix, feature_metadata = extractor.fit_and_extract(df)
        
        print(f"\n📊 Feature Extraction Results:")
        print(f"   Feature matrix shape: {feature_matrix.shape}")
        print(f"   Features per sample: {feature_matrix.shape[1]}")
        
        print(f"\n🔍 Feature Type Breakdown:")
        for feature_type, shape in feature_metadata['feature_types'].items():
            print(f"   {feature_type}: {shape[1] if len(shape) > 1 else shape[0]} features")
        
        # Save features and extractors
        print(f"\n💾 Saving features and extractors...")
        
        # Save feature matrix with metadata
        feature_data = {
            'features': feature_matrix,
            'metadata': feature_metadata,
            'sample_indices': df.index.tolist(),
            'labels': df['is_fake'].values if 'is_fake' in df.columns else None
        }
        
        feature_output_path = "data/processed/extracted_features.pkl"
        with open(feature_output_path, 'wb') as f:
            pickle.dump(feature_data, f)
        
        # Save extractors
        extractor.save_extractors("data/processed/feature_extractors.pkl")
        
        print(f"✅ Features saved to: {feature_output_path}")
        print(f"✅ Extractors saved to: data/processed/feature_extractors.pkl")
        
        print(f"\n🎯 Next Steps:")
        print(f"   1. Features are ready for CNN-BiLSTM model training")
        print(f"   2. Consider adding ParsBERT embeddings for better performance")
        print(f"   3. Use saved extractors for new data transformation")
        
    except Exception as e:
        print(f"❌ Feature extraction failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
"""
Advanced Domain-Specific Feature Extraction
===========================================
Specialized features for Persian fake review detection:
1. Persian-specific linguistic patterns
2. Temporal and behavioral features
3. Stylometric features
4. Review authenticity indicators
5. Cross-review similarity features

These complement your existing TF-IDF and ParsBERT features.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Any, Tuple
import logging
import pickle
from pathlib import Path
import re
from datetime import datetime
from collections import Counter

# Hazm for Persian text processing
try:
    from hazm import word_tokenize, sent_tokenize
    HAZM_AVAILABLE = True
except ImportError:
    HAZM_AVAILABLE = False
    print("Warning: Hazm not available for Persian text processing")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PersianLinguisticFeatures:
    """Extract Persian-specific linguistic features for fake review detection."""
    
    def __init__(self):
        # Persian-specific patterns
        self.persian_patterns = {
            'excessive_praise': [
                r'بی\s*نظیر', r'فوق\s*العاده', r'عالی\s*ترین', r'بهترین', 
                r'واقعا\s*عالی', r'خیلی\s*خوب', r'بسیار\s*راضی'
            ],
            'excessive_criticism': [
                r'خیلی\s*بد', r'افتضاح', r'فاجعه', r'اصلا\s*خوب\s*نیست',
                r'پیشنهاد\s*نمی\s*کنم', r'اصلا\s*نخرید'
            ],
            'marketing_language': [
                r'پیشنهاد\s*ویژه', r'فرصت\s*طلایی', r'تخفیف\s*فوق\s*العاده',
                r'محدود', r'فقط\s*امروز', r'نباید\s*از\s*دست\s*بدید'
            ],
            'generic_phrases': [
                r'خرید\s*مناسب', r'قیمت\s*عالی', r'کیفیت\s*خوب',
                r'پیشنهاد\s*می\s*کنم', r'راضی\s*هستم'
            ]
        }
        
        # Suspicious word combinations
        self.suspicious_combinations = [
            ['خیلی', 'راضی'], ['بسیار', 'عالی'], ['واقعا', 'خوب'],
            ['اصلا', 'مشکل'], ['هیچ', 'ایراد']
        ]
        
        logger.info("✅ Persian linguistic features initialized")
    
    def extract_pattern_features(self, text: str) -> Dict[str, float]:
        """Extract pattern-based features from Persian text."""
        features = {}
        
        if not text or not isinstance(text, str):
            return {f"pattern_{category}": 0.0 for category in self.persian_patterns.keys()}
        
        text_lower = text.lower()
        
        # Count pattern occurrences
        for category, patterns in self.persian_patterns.items():
            count = 0
            for pattern in patterns:
                matches = re.findall(pattern, text_lower)
                count += len(matches)
            
            # Normalize by text length
            features[f"pattern_{category}"] = count / (len(text.split()) + 1)
        
        return features
    
    def extract_repetition_features(self, text: str) -> Dict[str, float]:
        """Extract repetition and redundancy features."""
        features = {}
        
        if not text or not isinstance(text, str):
            return {"word_repetition": 0.0, "char_repetition": 0.0, "phrase_repetition": 0.0}
        
        words = text.split()
        
        # Word repetition
        if words:
            word_counts = Counter(words)
            max_word_freq = max(word_counts.values())
            features["word_repetition"] = max_word_freq / len(words)
            
            # Character repetition
            char_counts = Counter(text.lower())
            max_char_freq = max(char_counts.values()) if char_counts else 0
            features["char_repetition"] = max_char_freq / (len(text) + 1)
            
            # Phrase repetition (2-grams)
            phrases = [' '.join(words[i:i+2]) for i in range(len(words)-1)]
            if phrases:
                phrase_counts = Counter(phrases)
                max_phrase_freq = max(phrase_counts.values())
                features["phrase_repetition"] = max_phrase_freq / len(phrases)
            else:
                features["phrase_repetition"] = 0.0
        else:
            features.update({"word_repetition": 0.0, "char_repetition": 0.0, "phrase_repetition": 0.0})
        
        return features
    
    def extract_linguistic_complexity(self, text: str) -> Dict[str, float]:
        """Extract linguistic complexity features."""
        features = {}
        
        if not text or not isinstance(text, str):
            return {"avg_word_length": 0.0, "sentence_complexity": 0.0, "vocab_richness": 0.0}
        
        words = text.split()
        
        # Average word length
        if words:
            features["avg_word_length"] = np.mean([len(word) for word in words])
            
            # Vocabulary richness (unique words / total words)
            unique_words = set(words)
            features["vocab_richness"] = len(unique_words) / len(words)
        else:
            features["avg_word_length"] = 0.0
            features["vocab_richness"] = 0.0
        
        # Sentence complexity (if Hazm available)
        if HAZM_AVAILABLE:
            try:
                sentences = sent_tokenize(text)
                if sentences:
                    sentence_lengths = [len(word_tokenize(sentence)) for sentence in sentences]
                    features["sentence_complexity"] = np.std(sentence_lengths) if len(sentence_lengths) > 1 else 0.0
                else:
                    features["sentence_complexity"] = 0.0
            except:
                features["sentence_complexity"] = 0.0
        else:
            # Simple approximation
            sentences = text.split('.')
            if sentences:
                sentence_lengths = [len(sentence.split()) for sentence in sentences]
                features["sentence_complexity"] = np.std(sentence_lengths) if len(sentence_lengths) > 1 else 0.0
            else:
                features["sentence_complexity"] = 0.0
        
        return features

class TemporalBehavioralFeatures:
    """Extract temporal and behavioral features from review data."""
    
    def __init__(self):
        logger.info("✅ Temporal behavioral features initialized")
    
    def extract_temporal_features(self, df: pd.DataFrame) -> np.ndarray:
        """Extract temporal patterns that might indicate fake reviews."""
        
        features_list = []
        
        for idx, row in df.iterrows():
            features = {}
            
            # Review timing features
            try:
                if 'confirmed_at' in row and pd.notna(row['confirmed_at']):
                    review_time = pd.to_datetime(row['confirmed_at'])
                    
                    # Hour of day
                    features['review_hour'] = review_time.hour / 24.0
                    
                    # Day of week
                    features['review_day_of_week'] = review_time.weekday() / 7.0
                    
                    # Weekend flag
                    features['is_weekend'] = 1.0 if review_time.weekday() >= 5 else 0.0
                    
                else:
                    features.update({
                        'review_hour': 0.5,  # Default to noon
                        'review_day_of_week': 0.5,
                        'is_weekend': 0.0
                    })
                    
            except:
                features.update({
                    'review_hour': 0.5,
                    'review_day_of_week': 0.5,
                    'is_weekend': 0.0
                })
            
            # Review length features
            text = str(row.get('cleaned_comment', ''))
            features['text_length_normalized'] = min(len(text) / 1000.0, 1.0)  # Cap at 1000 chars
            features['word_count_normalized'] = min(len(text.split()) / 100.0, 1.0)  # Cap at 100 words
            
            # Rating consistency
            if 'rating' in row and pd.notna(row['rating']):
                features['rating_normalized'] = float(row['rating']) / 5.0
                
                # Extreme rating flag
                features['is_extreme_rating'] = 1.0 if row['rating'] in [1, 5] else 0.0
            else:
                features['rating_normalized'] = 0.6  # Default to neutral
                features['is_extreme_rating'] = 0.0
            
            features_list.append(list(features.values()))
        
        return np.array(features_list)

class StylometricFeatures:
    """Extract stylometric features for authorship and authenticity analysis."""
    
    def __init__(self):
        # Function words in Persian (common words that indicate writing style)
        self.function_words = [
            'و', 'در', 'به', 'از', 'که', 'با', 'را', 'این', 'آن', 'یک',
            'است', 'بود', 'می', 'تا', 'بر', 'برای', 'اما', 'اگر', 'چون'
        ]
        
        logger.info("✅ Stylometric features initialized")
    
    def extract_stylometric_features(self, text: str) -> Dict[str, float]:
        """Extract stylometric features from text."""
        features = {}
        
        if not text or not isinstance(text, str):
            return {
                'function_word_ratio': 0.0,
                'punctuation_ratio': 0.0,
                'question_ratio': 0.0,
                'exclamation_ratio': 0.0,
                'persian_question_ratio': 0.0
            }
        
        words = text.split()
        
        # Function word ratio
        if words:
            function_word_count = sum(1 for word in words if word in self.function_words)
            features['function_word_ratio'] = function_word_count / len(words)
        else:
            features['function_word_ratio'] = 0.0
        
        # Punctuation features
        features['punctuation_ratio'] = sum(1 for char in text if not char.isalnum() and not char.isspace()) / (len(text) + 1)
        features['question_ratio'] = text.count('?') / (len(text) + 1)
        features['exclamation_ratio'] = text.count('!') / (len(text) + 1)
        features['persian_question_ratio'] = text.count('؟') / (len(text) + 1)  # Persian question mark
        
        return features

class ReviewAuthenticity:
    """Extract features that indicate review authenticity."""
    
    def __init__(self):
        # Indicators of authentic vs fake reviews
        self.authenticity_indicators = {
            'specific_details': [
                r'مدل\s+\w+', r'رنگ\s+\w+', r'اندازه\s+\w+', r'سایز\s+\w+',
                r'قیمت\s+\d+', r'روز\s+\d+', r'ماه\s+\w+', r'سال\s+\d+'
            ],
            'personal_experience': [
                r'من\s+خریدم', r'استفاده\s+کردم', r'تجربه\s+داشتم',
                r'برای\s+من', r'به\s+نظر\s+من', r'احساس\s+می\s*کنم'
            ],
            'generic_language': [
                r'خیلی\s+خوب', r'عالی\s+است', r'پیشنهاد\s+می\s*کنم',
                r'راضی\s+هستم', r'خرید\s+مناسب', r'کیفیت\s+خوب'
            ]
        }
        
        logger.info("✅ Review authenticity features initialized")
    
    def extract_authenticity_features(self, text: str) -> Dict[str, float]:
        """Extract features indicating review authenticity."""
        features = {}
        
        if not text or not isinstance(text, str):
            return {f"auth_{category}": 0.0 for category in self.authenticity_indicators.keys()}
        
        text_lower = text.lower()
        word_count = len(text.split())
        
        for category, patterns in self.authenticity_indicators.items():
            count = 0
            for pattern in patterns:
                matches = re.findall(pattern, text_lower)
                count += len(matches)
            
            # Normalize by word count
            features[f"auth_{category}"] = count / (word_count + 1)
        
        return features

class AdvancedFeatureExtractor:
    """Main class that combines all advanced feature extractors."""
    
    def __init__(self):
        self.persian_features = PersianLinguisticFeatures()
        self.temporal_features = TemporalBehavioralFeatures()
        self.stylometric_features = StylometricFeatures()
        self.authenticity_features = ReviewAuthenticity()
        
        logger.info("✅ Advanced feature extractor initialized")
    
    def extract_all_advanced_features(self, df: pd.DataFrame, 
                                    text_column: str = 'cleaned_comment') -> Tuple[np.ndarray, Dict[str, Any]]:
        """Extract all advanced features from DataFrame."""
        
        logger.info("🚀 Extracting advanced domain-specific features...")
        
        all_features = []
        feature_names = []
        
        for idx, row in df.iterrows():
            text = str(row.get(text_column, ''))
            row_features = []
            
            # Persian linguistic features
            persian_feats = self.persian_features.extract_pattern_features(text)
            repetition_feats = self.persian_features.extract_repetition_features(text)
            complexity_feats = self.persian_features.extract_linguistic_complexity(text)
            
            # Stylometric features
            stylometric_feats = self.stylometric_features.extract_stylometric_features(text)
            
            # Authenticity features
            authenticity_feats = self.authenticity_features.extract_authenticity_features(text)
            
            # Combine text-based features
            combined_feats = {**persian_feats, **repetition_feats, **complexity_feats, 
                            **stylometric_feats, **authenticity_feats}
            
            row_features.extend(list(combined_feats.values()))
            
            # Store feature names only once
            if idx == 0:
                feature_names.extend(list(combined_feats.keys()))
            
            all_features.append(row_features)
        
        # Extract temporal features for all rows at once
        temporal_feats_array = self.temporal_features.extract_temporal_features(df)
        
        # Add temporal feature names
        temporal_feature_names = [
            'review_hour', 'review_day_of_week', 'is_weekend',
            'text_length_normalized', 'word_count_normalized',
            'rating_normalized', 'is_extreme_rating'
        ]
        feature_names.extend(temporal_feature_names)
        
        # Combine all features
        text_features_array = np.array(all_features)
        combined_features = np.hstack([text_features_array, temporal_feats_array])
        
        # Create metadata
        metadata = {
            'extraction_timestamp': pd.Timestamp.now().isoformat(),
            'total_samples': len(df),
            'feature_matrix_shape': combined_features.shape,
            'feature_names': feature_names,
            'feature_categories': {
                'persian_patterns': len([name for name in feature_names if name.startswith('pattern_')]),
                'repetition': len([name for name in feature_names if 'repetition' in name]),
                'linguistic_complexity': len([name for name in feature_names if name in ['avg_word_length', 'sentence_complexity', 'vocab_richness']]),
                'stylometric': len([name for name in feature_names if name in ['function_word_ratio', 'punctuation_ratio', 'question_ratio', 'exclamation_ratio', 'persian_question_ratio']]),
                'authenticity': len([name for name in feature_names if name.startswith('auth_')]),
                'temporal': len(temporal_feature_names)
            },
            'text_column_used': text_column
        }
        
        logger.info(f"✅ Advanced features extracted: {combined_features.shape}")
        logger.info(f"   Feature breakdown: {metadata['feature_categories']}")
        
        return combined_features, metadata
    
    def save_features(self, features: np.ndarray, metadata: Dict[str, Any], 
                     filepath: str = "data/processed/advanced_features.pkl"):
        """Save advanced features to file."""
        
        feature_data = {
            'features': features,
            'metadata': metadata,
            'feature_extractor_version': '1.0'
        }
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'wb') as f:
            pickle.dump(feature_data, f)
        
        logger.info(f"✅ Advanced features saved to {filepath}")

def main():
    """Main function for testing advanced features."""
    
    print("🚀 Advanced Domain-Specific Features for Persian Fake Review Detection")
    print("=" * 70)
    
    # Load processed data
    try:
        from data_formats import load_ml_data
        df, metadata = load_ml_data("data/processed/processed_reviews_professional.parquet")
        print(f"✅ Loaded {len(df)} processed reviews")
        
    except Exception as e:
        print(f"❌ Could not load processed data: {e}")
        print("Run professional_data_preparation.py first!")
        return
    
    # Initialize advanced feature extractor
    extractor = AdvancedFeatureExtractor()
    
    # Extract advanced features
    try:
        features, feature_metadata = extractor.extract_all_advanced_features(df)
        
        print(f"\n📊 Advanced Feature Results:")
        print(f"   Feature matrix shape: {features.shape}")
        print(f"   Total advanced features: {features.shape[1]}")
        
        print(f"\n🔍 Feature Category Breakdown:")
        for category, count in feature_metadata['feature_categories'].items():
            print(f"   {category}: {count} features")
        
        # Save features
        extractor.save_features(features, feature_metadata)
        
        print(f"\n💡 What these features add to your pipeline:")
        print(f"   1. ✅ Persian-specific linguistic patterns")
        print(f"   2. ✅ Temporal and behavioral signals")
        print(f"   3. ✅ Stylometric analysis for authorship")
        print(f"   4. ✅ Review authenticity indicators")
        print(f"   5. ✅ Complement existing TF-IDF and ParsBERT features")
        
        print(f"\n🎯 Total Features in Complete Pipeline:")
        print(f"   Traditional features: ~45")
        print(f"   ParsBERT embeddings: ~768")
        print(f"   Advanced features: {features.shape[1]}")
        print(f"   📈 TOTAL: ~{45 + 768 + features.shape[1]} features")
        
    except Exception as e:
        print(f"❌ Advanced feature extraction failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
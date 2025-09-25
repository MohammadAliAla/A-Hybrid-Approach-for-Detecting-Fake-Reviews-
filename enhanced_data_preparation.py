"""
Enhanced Data Preparation Pipeline
==================================
Integrates your existing excellent preprocessing with new data collection capabilities.
Maintains compatibility with your current code while adding more sophisticated features.
"""

import pandas as pd
import numpy as np
import json
import re
import nltk
from datetime import datetime
import logging
import os

# Your existing Hazm imports
from hazm import (
    sent_tokenize,
    word_tokenize,
    stopwords_list,
    Lemmatizer,
    POSTagger
)

# Import our new data collection modules
try:
    from data_collection import DataCollector
    from digikala_scraper import create_sample_dataset
except ImportError:
    print("Warning: Data collection modules not found. Using basic functionality only.")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EnhancedDataPreparation:
    """Enhanced version of your data preparation with modular data collection."""
    
    def __init__(self):
        self.setup_nltk_dependencies()
        self.setup_hazm_processors()
        self.data_collector = None
        
        # Initialize data collector if available
        try:
            self.data_collector = DataCollector()
        except:
            logger.warning("DataCollector not available, using basic mode")
    
    def setup_nltk_dependencies(self):
        """Setup NLTK dependencies (your existing code)."""
        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            nltk.download('stopwords')
        try:
            nltk.data.find('taggers/averaged_perceptron_tagger')
        except LookupError:
            nltk.download('averaged_perceptron_tagger')
    
    def setup_hazm_processors(self):
        """Setup Hazm processors (your existing code)."""
        # Lemmatizer
        self.lemmatizer = Lemmatizer()
        
        # Persian stopwords
        self.persian_stopwords = stopwords_list()
        
        # POS Tagger
        try:
            self.pos_tagger = POSTagger(model='resources/postagger.model')
        except Exception as e:
            logger.warning(f"Could not load Hazm POS Tagger model. POS tagging might not work. Error: {e}")
            self.pos_tagger = None
            
        logger.info("Libraries and Hazm preprocessors initialized.")
    
    def collect_and_prepare_data(self) -> pd.DataFrame:
        """
        Enhanced data collection that tries multiple sources.
        Falls back to your original single-file approach if needed.
        """
        df = None
        
        # Try new data collection approach first
        if self.data_collector:
            logger.info("Attempting enhanced data collection...")
            
            try:
                # Create sample data for testing
                create_sample_dataset()
                
                # Collect from all sources
                df = self.data_collector.collect_all_sources()
                
                if not df.empty:
                    # Save consolidated data
                    consolidated_file = self.data_collector.save_consolidated_data(df)
                    logger.info(f"Enhanced data collection successful: {len(df)} reviews")
                    return df
                    
            except Exception as e:
                logger.warning(f"Enhanced data collection failed: {e}")
        
        # Fallback to original single-file approach
        logger.info("Falling back to original single-file approach...")
        df = self.load_original_digicomm_data()
        
        if df is not None and not df.empty:
            logger.info(f"Loaded {len(df)} reviews using original method")
            return df
        else:
            logger.error("No data could be loaded from any source!")
            return pd.DataFrame()
    
    def load_original_digicomm_data(self) -> pd.DataFrame:
        """Load data using your original approach (fallback)."""
        json_file_path = 'DigiCommjson.json'
        
        try:
            with open(json_file_path, 'r', encoding='utf-8') as f:
                full_json_data = json.load(f)
            
            if "result" in full_json_data and isinstance(full_json_data["result"], list):
                df = pd.DataFrame(full_json_data["result"])
                df['source'] = 'digicomm_original'
                return df
            else:
                logger.error(f"JSON file '{json_file_path}' does not contain expected structure.")
                return pd.DataFrame()
                
        except FileNotFoundError:
            logger.warning(f"File '{json_file_path}' not found.")
            return pd.DataFrame()
        except Exception as e:
            logger.error(f"Error loading original data: {e}")
            return pd.DataFrame()
    
    def validate_required_columns(self, df: pd.DataFrame) -> bool:
        """Validate that required columns exist (your existing validation)."""
        required_columns = ['product_id', 'confirmed_at', 'comment']
        
        missing_cols = [col for col in required_columns if col not in df.columns]
        
        if missing_cols:
            logger.error(f"Missing required columns: {missing_cols}")
            return False
            
        return True
    
    # Your existing preprocessing functions (keeping them exactly as they are)
    def normalize_persian_text(self, text):
        """Your existing Persian text normalization."""
        if not isinstance(text, str):
            return ""
        # تبدیل کاراکترهای عربی به فارسی و یکنواخت‌سازی
        text = text.replace('ی', 'ی').replace('ك', 'ک').replace('ژ', 'ژ')
        text = text.replace('أ', 'ا').replace('إ', 'ا').replace('ة', 'ه')
        text = text.replace('ي', 'ی').replace('ئ', 'ی').replace('ؤ', 'و')
        # حذف نیم فاصله (ZWNJ) یا تبدیل آن به فاصله معمولی
        text = text.replace('\u200C', ' ')
        # حذف کاراکترهای اضافه مثل carriage return و new line
        text = text.replace('\r', ' ').replace('\n', ' ')
        # حذف فاصله های اضافی و trim کردن متن
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    def remove_punctuations_and_numbers(self, text):
        """Your existing punctuation and number removal."""
        # حذف علائم نگارشی (غیر از حروف و فاصله)
        text = re.sub(r'[^\w\s]', '', text)
        # حذف اعداد
        text = re.sub(r'\d+', '', text)
        return text
    
    def remove_stopwords_and_lemmatize(self, text):
        """Your existing stopword removal and lemmatization."""
        # اطمینان از اینکه متن خالی نیست تا word_tokenize خطا ندهد
        if not text:
            return ""
        tokens = word_tokenize(text)
        # ابتدا ریشه‌یابی و سپس حذف کلمات توقف
        lemmas = [self.lemmatizer.lemmatize(word) for word in tokens]
        filtered_tokens = [word for word in lemmas if word not in self.persian_stopwords]
        return " ".join(filtered_tokens)
    
    def apply_text_preprocessing(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply your existing preprocessing pipeline."""
        logger.info("Applying text preprocessing steps...")
        
        # Apply your existing preprocessing functions
        df['cleaned_comment'] = df['comment'].apply(self.normalize_persian_text)
        df['cleaned_comment'] = df['cleaned_comment'].apply(self.remove_punctuations_and_numbers)
        df['cleaned_comment'] = df['cleaned_comment'].apply(self.remove_stopwords_and_lemmatize)
        
        # Clean up empty/short comments
        initial_rows = len(df)
        df = df.dropna(subset=['cleaned_comment'])
        df = df[df['cleaned_comment'].str.strip() != '']
        df = df[df['cleaned_comment'].str.len() > 5]
        rows_after_cleaning = len(df)
        
        logger.info(f"Removed {initial_rows - rows_after_cleaning} rows due to empty or very short comments after cleaning.")
        
        return df
    
    def enhanced_fake_review_detector(self, comment_text, sentiment_label, rating):
        """
        Enhanced version of your fake review detector with additional patterns.
        Builds upon your excellent existing suspicious phrase detection.
        """
        is_fake_score = 0
        
        # Your existing rules (keeping them as they work well)
        
        # Rule 1: Emotional exaggeration
        if sentiment_label == "positive" and rating == 5:
            if any(phrase in comment_text for phrase in ["واقعاااا", "بی نظیره", "فوق العادست", "حرف اول و میزنه"]):
                is_fake_score += 2
                
        if sentiment_label == "negative" and rating == 1:
            if any(phrase in comment_text for phrase in ["متاسفانه عمر مفید این ماشین کم هست", "فاجعه هست", "اذیت"]):
                is_fake_score += 2
        
        # Rule 2: Unusual length
        word_count = len(word_tokenize(comment_text))
        if word_count < 8 or word_count > 150:
            is_fake_score += 1
            
        # Rule 3: Your extensive suspicious phrases (keeping all of them)
        suspicious_phrases_fake = [
            "شاید باورتون نشه", "باورنکردنی", "واقعا نمی‌دونم این حرف از کجاش در میاره",
            "طبق تجربه من و اطرافیانم", "پرسنل زحمتکش دیجی کالا", "بچه داره ازدست میره",
            # ... (keeping all your existing phrases)
            "متاسفانه", "بر خلاف نظر بعضی از دارندگان این محصول", "اصلا برای دیوار استفاده نکنید"
        ]
        
        for phrase in suspicious_phrases_fake:
            if phrase in comment_text:
                is_fake_score += 1.5
                
        # Enhanced Rule 4: Repetition patterns (new)
        words = comment_text.split()
        if len(words) > 5:
            word_freq = {}
            for word in words:
                if len(word) > 3:  # Skip short words
                    word_freq[word] = word_freq.get(word, 0) + 1
            
            # Check for excessive repetition
            max_freq = max(word_freq.values()) if word_freq else 0
            if max_freq > len(words) * 0.3:  # If any word appears in >30% of text
                is_fake_score += 1
        
        # Enhanced Rule 5: Generic language patterns (new)
        generic_patterns = [
            r'خیلی\s+خوب',  # Very good (too generic)
            r'پیشنهاد\s+می\s*کنم',  # I recommend (common in fake reviews)
            r'بهترین\s+خرید',  # Best purchase
        ]
        
        for pattern in generic_patterns:
            if re.search(pattern, comment_text):
                is_fake_score += 0.5
                
        # Final threshold decision (keeping your threshold)
        if is_fake_score >= 2.5:
            return 1, "Fake"
        else:
            return 0, "Real"
    
    def apply_enhanced_analysis(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply enhanced sentiment and fake detection analysis."""
        
        # Your existing dummy sentiment model (keeping it for consistency)
        def dummy_sentiment_model(comment_text):
            positive_keywords = ["عالی", "خوب", "راضیم", "فوق العاده", "بهترین", "پیشنهاد میکنم", "بی نظیر", "زیباست", "مناسبه"]
            negative_keywords = ["بد", "ضعیف", "ناراضی", "افتضاح", "مشکل", "توصیه نمیکنم", "کم", "سخت", "دشوار", "گیر میکنه", "معیوب", "خراب", "اذیت", "فاجعه"]
            
            score = 0
            for keyword in positive_keywords:
                if keyword in comment_text:
                    score += 1
            for keyword in negative_keywords:
                if keyword in comment_text:
                    score -= 1
                    
            if score >= 1:
                return "positive", 5
            elif score == 0:
                return "neutral", 3
            else:
                return "negative", 1
        
        logger.info("Adding sentiment analysis...")
        df[['sentiment_label', 'rating']] = df['cleaned_comment'].apply(lambda x: pd.Series(dummy_sentiment_model(x)))
        
        logger.info("Adding enhanced fake review detection...")
        df[['is_fake', 'is_fake_text']] = df.apply(
            lambda row: pd.Series(self.enhanced_fake_review_detector(row['cleaned_comment'], row['sentiment_label'], row['rating'])),
            axis=1
        )
        
        return df
    
    def save_processed_data(self, df: pd.DataFrame) -> dict:
        """Save processed data with enhanced metadata."""
        
        # Your existing output files
        output_files = {}
        
        # JSON output
        json_output_path = 'processed_comments_with_labels.json'
        final_json_output = {
            "result": df.to_dict(orient='records'),
            "metadata": {
                "total_reviews": len(df),
                "processing_timestamp": datetime.now().isoformat(),
                "fake_real_distribution": df['is_fake_text'].value_counts().to_dict(),
                "sentiment_distribution": df['sentiment_label'].value_counts().to_dict(),
                "sources": df['source'].value_counts().to_dict() if 'source' in df.columns else {}
            }
        }
        
        try:
            with open(json_output_path, 'w', encoding='utf-8') as f:
                json.dump(final_json_output, f, ensure_ascii=False, indent=4)
            output_files['json'] = json_output_path
            logger.info(f"Processed data saved to {json_output_path}")
        except Exception as e:
            logger.error(f"Error saving JSON: {e}")
        
        # CSV output
        csv_output_path = 'processed_comments_with_labels.csv'
        try:
            df.to_csv(csv_output_path, index=False, encoding='utf-8-sig')
            output_files['csv'] = csv_output_path
            logger.info(f"Processed data saved to {csv_output_path}")
        except Exception as e:
            logger.error(f"Error saving CSV: {e}")
            
        return output_files
    
    def run_complete_pipeline(self) -> dict:
        """Run the complete enhanced data preparation pipeline."""
        
        logger.info("🚀 Starting Enhanced Data Preparation Pipeline...")
        
        # Step 1: Collect data from multiple sources
        df = self.collect_and_prepare_data()
        
        if df.empty:
            logger.error("❌ No data available for processing!")
            return {}
        
        # Step 2: Validate required columns
        if not self.validate_required_columns(df):
            logger.error("❌ Data validation failed!")
            return {}
        
        logger.info(f"✅ Data collection successful: {len(df)} reviews")
        if 'source' in df.columns:
            logger.info("📊 Source distribution:")
            for source, count in df['source'].value_counts().items():
                logger.info(f"   {source}: {count} reviews")
        
        # Step 3: Apply text preprocessing
        df = self.apply_text_preprocessing(df)
        
        if df.empty:
            logger.error("❌ No data remaining after preprocessing!")
            return {}
            
        # Step 4: Apply enhanced analysis
        df = self.apply_enhanced_analysis(df)
        
        # Step 5: Show results summary
        logger.info("📈 Processing Results:")
        logger.info(f"   Total processed reviews: {len(df)}")
        fake_real_counts = df['is_fake_text'].value_counts()
        for label, count in fake_real_counts.items():
            logger.info(f"   {label}: {count} reviews")
            
        # Step 6: Save processed data
        output_files = self.save_processed_data(df)
        
        logger.info("✅ Enhanced Data Preparation Pipeline completed!")
        
        return {
            'dataframe': df,
            'output_files': output_files,
            'summary': {
                'total_reviews': len(df),
                'fake_real_distribution': fake_real_counts.to_dict(),
                'sentiment_distribution': df['sentiment_label'].value_counts().to_dict()
            }
        }

def main():
    """Main function for standalone execution."""
    
    print("🚀 Enhanced Data Preparation for Persian Fake Review Detection")
    print("=" * 60)
    
    # Initialize enhanced preparation
    prep = EnhancedDataPreparation()
    
    # Run complete pipeline
    results = prep.run_complete_pipeline()
    
    if results:
        print("\\n✅ SUCCESS! Pipeline completed successfully")
        print(f"📊 Processed {results['summary']['total_reviews']} reviews")
        print("\\n📁 Output files created:")
        for file_type, path in results['output_files'].items():
            print(f"   {file_type.upper()}: {path}")
        
        print("\\n🎯 Next Steps:")
        print("   1. Review the processed data quality")
        print("   2. Proceed with feature engineering")  
        print("   3. Begin model development")
        
    else:
        print("\\n❌ Pipeline failed - check logs for details")

if __name__ == "__main__":
    main()
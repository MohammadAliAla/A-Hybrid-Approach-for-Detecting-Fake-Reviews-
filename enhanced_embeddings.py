"""
Enhanced Multi-Model Embeddings Pipeline
========================================
Supports multiple Persian NLP models for comprehensive feature extraction:
1. ParsBERT variants (base, v2)
2. Sentence transformers
3. FastText Persian embeddings
4. Custom domain-specific embeddings

For fake review detection, diversity in embeddings improves robustness.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional, Union
import logging
from pathlib import Path
import pickle
from abc import ABC, abstractmethod

# Optional imports with graceful fallbacks
try:
    from transformers import AutoTokenizer, AutoModel
    import torch
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("Warning: transformers not available")

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    print("Info: sentence-transformers not available")

try:
    import fasttext
    FASTTEXT_AVAILABLE = True
except ImportError:
    FASTTEXT_AVAILABLE = False
    print("Info: fasttext not available")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class BaseEmbedder(ABC):
    """Base class for all embedding extractors."""
    
    @abstractmethod
    def extract_embeddings(self, texts: List[str]) -> np.ndarray:
        pass
    
    @abstractmethod
    def get_embedding_dim(self) -> int:
        pass

class EnhancedParsBERTEmbedder(BaseEmbedder):
    """Enhanced ParsBERT with multiple model variants support."""
    
    AVAILABLE_MODELS = {
        'parsbert_base': "HooshvareLab/bert-base-parsbert-uncased",
        'parsbert_v2': "HooshvareLab/bert-fa-base-uncased", 
        'multilingual_bert': "bert-base-multilingual-uncased"
    }
    
    def __init__(self, model_variant: str = 'parsbert_base', **kwargs):
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("transformers library required")
            
        self.model_name = self.AVAILABLE_MODELS.get(model_variant, model_variant)
        self.model_variant = model_variant
        self.max_length = kwargs.get('max_length', 128)
        self.batch_size = kwargs.get('batch_size', 16)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.tokenizer = None
        self.model = None
        self.is_loaded = False
        
        logger.info(f"✅ Enhanced ParsBERT embedder initialized")
        logger.info(f"   Variant: {model_variant}")
        logger.info(f"   Model: {self.model_name}")
    
    def load_model(self):
        """Load the specified ParsBERT model."""
        if self.is_loaded:
            return
            
        logger.info(f"🔄 Loading {self.model_variant}...")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModel.from_pretrained(self.model_name)
            self.model.to(self.device)
            self.model.eval()
            
            self.is_loaded = True
            logger.info(f"✅ {self.model_variant} loaded successfully")
            
        except Exception as e:
            logger.error(f"❌ Failed to load {self.model_variant}: {e}")
            raise
    
    def extract_embeddings(self, texts: List[str]) -> np.ndarray:
        """Extract embeddings using the loaded model."""
        if not self.is_loaded:
            self.load_model()
            
        logger.info(f"🔄 Extracting {self.model_variant} embeddings for {len(texts)} texts...")
        
        all_embeddings = []
        
        for i in range(0, len(texts), self.batch_size):
            batch_texts = texts[i:i + self.batch_size]
            batch_embeddings = self._encode_batch(batch_texts)
            all_embeddings.extend(batch_embeddings)
        
        embeddings_array = np.array(all_embeddings)
        logger.info(f"✅ {self.model_variant} embeddings extracted: {embeddings_array.shape}")
        
        return embeddings_array
    
    def _encode_batch(self, texts: List[str]) -> List[np.ndarray]:
        """Encode a batch of texts."""
        encoded = self.tokenizer(
            texts, add_special_tokens=True, max_length=self.max_length,
            truncation=True, padding=True, return_tensors='pt'
        )
        
        input_ids = encoded['input_ids'].to(self.device)
        attention_mask = encoded['attention_mask'].to(self.device)
        
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            # Use [CLS] token for sentence representation
            cls_embeddings = outputs.last_hidden_state[:, 0, :]
        
        return cls_embeddings.cpu().numpy().tolist()
    
    def get_embedding_dim(self) -> int:
        """Return embedding dimension."""
        if not self.is_loaded:
            self.load_model()
        return self.model.config.hidden_size

class SentenceTransformerEmbedder(BaseEmbedder):
    """Sentence transformer embedder for Persian."""
    
    AVAILABLE_MODELS = {
        'multilingual': 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2',
        'labse': 'sentence-transformers/LaBSE'
    }
    
    def __init__(self, model_variant: str = 'multilingual'):
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError("sentence-transformers library required")
            
        self.model_name = self.AVAILABLE_MODELS.get(model_variant, model_variant)
        self.model_variant = model_variant
        self.model = None
        self.is_loaded = False
        
        logger.info(f"✅ Sentence transformer embedder initialized: {model_variant}")
    
    def load_model(self):
        """Load sentence transformer model."""
        if self.is_loaded:
            return
            
        logger.info(f"🔄 Loading sentence transformer {self.model_variant}...")
        
        try:
            self.model = SentenceTransformer(self.model_name)
            self.is_loaded = True
            logger.info(f"✅ Sentence transformer {self.model_variant} loaded")
        except Exception as e:
            logger.error(f"❌ Failed to load sentence transformer: {e}")
            raise
    
    def extract_embeddings(self, texts: List[str]) -> np.ndarray:
        """Extract sentence transformer embeddings."""
        if not self.is_loaded:
            self.load_model()
            
        logger.info(f"🔄 Extracting sentence transformer embeddings...")
        embeddings = self.model.encode(texts, show_progress_bar=True)
        
        logger.info(f"✅ Sentence transformer embeddings: {embeddings.shape}")
        return embeddings
    
    def get_embedding_dim(self) -> int:
        """Return embedding dimension."""
        if not self.is_loaded:
            self.load_model()
        return self.model.get_sentence_embedding_dimension()

class FastTextEmbedder(BaseEmbedder):
    """FastText embedder for Persian."""
    
    def __init__(self, model_path: Optional[str] = None, vector_size: int = 300):
        if not FASTTEXT_AVAILABLE:
            raise ImportError("fasttext library required")
            
        self.model_path = model_path
        self.vector_size = vector_size
        self.model = None
        self.is_loaded = False
        
        logger.info(f"✅ FastText embedder initialized")
    
    def load_model(self):
        """Load FastText model."""
        if self.is_loaded:
            return
            
        if self.model_path and Path(self.model_path).exists():
            logger.info(f"🔄 Loading FastText model from {self.model_path}...")
            try:
                self.model = fasttext.load_model(self.model_path)
                self.is_loaded = True
                logger.info(f"✅ FastText model loaded")
            except Exception as e:
                logger.error(f"❌ Failed to load FastText model: {e}")
                raise
        else:
            logger.warning("⚠️ No FastText model path provided or file not found")
            raise ValueError("FastText model path required")
    
    def extract_embeddings(self, texts: List[str]) -> np.ndarray:
        """Extract FastText embeddings using word averaging."""
        if not self.is_loaded:
            self.load_model()
            
        logger.info(f"🔄 Extracting FastText embeddings...")
        embeddings = []
        
        for text in texts:
            # Simple word averaging for sentence embeddings
            words = text.split()
            if words:
                word_vectors = [self.model.get_word_vector(word) for word in words]
                sentence_vector = np.mean(word_vectors, axis=0)
            else:
                sentence_vector = np.zeros(self.vector_size)
            embeddings.append(sentence_vector)
        
        embeddings_array = np.array(embeddings)
        logger.info(f"✅ FastText embeddings: {embeddings_array.shape}")
        return embeddings_array
    
    def get_embedding_dim(self) -> int:
        """Return embedding dimension."""
        return self.vector_size

class MockEmbedder(BaseEmbedder):
    """Mock embedder for testing when models are not available."""
    
    def __init__(self, embedding_dim: int = 768, model_name: str = "mock"):
        self.embedding_dim = embedding_dim
        self.model_name = model_name
        logger.warning(f"⚠️ Using mock embedder: {model_name}")
    
    def extract_embeddings(self, texts: List[str]) -> np.ndarray:
        """Generate random embeddings."""
        embeddings = np.random.randn(len(texts), self.embedding_dim).astype(np.float32)
        logger.warning(f"⚠️ Generated mock {self.model_name} embeddings: {embeddings.shape}")
        return embeddings
    
    def get_embedding_dim(self) -> int:
        return self.embedding_dim

class MultiModelEmbeddingPipeline:
    """
    Multi-model embedding pipeline that combines different embedding approaches
    for comprehensive Persian text representation.
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or self._get_default_config()
        self.embedders: Dict[str, BaseEmbedder] = {}
        self.is_initialized = False
        
        logger.info("✅ Multi-model embedding pipeline initialized")
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration for embedders."""
        return {
            'parsbert_base': {
                'enabled': TRANSFORMERS_AVAILABLE,
                'weight': 1.0
            },
            'sentence_transformer': {
                'enabled': SENTENCE_TRANSFORMERS_AVAILABLE,
                'weight': 0.8
            },
            'fasttext': {
                'enabled': False,  # Requires model file
                'weight': 0.6,
                'model_path': None
            }
        }
    
    def initialize_embedders(self):
        """Initialize all enabled embedders."""
        if self.is_initialized:
            return
            
        logger.info("🔄 Initializing multi-model embedders...")
        
        # ParsBERT variants
        if self.config['parsbert_base']['enabled']:
            try:
                self.embedders['parsbert_base'] = EnhancedParsBERTEmbedder('parsbert_base')
            except:
                logger.warning("ParsBERT base not available, using mock")
                self.embedders['parsbert_base'] = MockEmbedder(768, "parsbert_base")
        
        # Sentence transformers
        if self.config['sentence_transformer']['enabled']:
            try:
                self.embedders['sentence_transformer'] = SentenceTransformerEmbedder('multilingual')
            except:
                logger.warning("Sentence transformer not available, using mock")
                self.embedders['sentence_transformer'] = MockEmbedder(384, "sentence_transformer")
        
        # FastText
        if self.config['fasttext']['enabled'] and self.config['fasttext']['model_path']:
            try:
                self.embedders['fasttext'] = FastTextEmbedder(self.config['fasttext']['model_path'])
            except:
                logger.warning("FastText not available, using mock")
                self.embedders['fasttext'] = MockEmbedder(300, "fasttext")
        
        # Add mock embedders if no real ones available
        if not self.embedders:
            logger.warning("No embedders available, using mock ParsBERT")
            self.embedders['parsbert_base'] = MockEmbedder(768, "parsbert_base")
        
        self.is_initialized = True
        logger.info(f"✅ Initialized {len(self.embedders)} embedders: {list(self.embedders.keys())}")
    
    def extract_all_embeddings(self, df: pd.DataFrame, 
                              text_column: str = 'cleaned_comment') -> Dict[str, np.ndarray]:
        """Extract embeddings from all available models."""
        if not self.is_initialized:
            self.initialize_embedders()
        
        texts = df[text_column].fillna('').astype(str).tolist()
        all_embeddings = {}
        
        logger.info(f"🚀 Extracting embeddings from {len(self.embedders)} models...")
        
        for embedder_name, embedder in self.embedders.items():
            try:
                embeddings = embedder.extract_embeddings(texts)
                all_embeddings[embedder_name] = embeddings
                logger.info(f"✅ {embedder_name}: {embeddings.shape}")
            except Exception as e:
                logger.error(f"❌ {embedder_name} failed: {e}")
                # Use mock as fallback
                mock_embedder = MockEmbedder(768, embedder_name)
                all_embeddings[embedder_name] = mock_embedder.extract_embeddings(texts)
        
        return all_embeddings
    
    def combine_embeddings(self, all_embeddings: Dict[str, np.ndarray],
                          method: str = 'concatenate') -> np.ndarray:
        """Combine multiple embeddings into a single representation."""
        
        if method == 'concatenate':
            # Simple concatenation
            embedding_list = []
            for embedder_name, embeddings in all_embeddings.items():
                weight = self.config.get(embedder_name, {}).get('weight', 1.0)
                weighted_embeddings = embeddings * weight
                embedding_list.append(weighted_embeddings)
            
            combined = np.hstack(embedding_list)
            logger.info(f"✅ Combined embeddings (concatenate): {combined.shape}")
            
        elif method == 'weighted_average':
            # Weighted average (requires same dimensions)
            total_weight = 0
            combined = None
            
            for embedder_name, embeddings in all_embeddings.items():
                weight = self.config.get(embedder_name, {}).get('weight', 1.0)
                
                if combined is None:
                    combined = embeddings * weight
                else:
                    # Only average if dimensions match
                    if embeddings.shape[1] == combined.shape[1]:
                        combined += embeddings * weight
                    else:
                        logger.warning(f"Dimension mismatch for {embedder_name}, skipping weighted average")
                        continue
                        
                total_weight += weight
            
            if combined is not None and total_weight > 0:
                combined = combined / total_weight
                logger.info(f"✅ Combined embeddings (weighted_average): {combined.shape}")
            
        else:
            raise ValueError(f"Unknown combination method: {method}")
        
        return combined
    
    def save_embeddings(self, all_embeddings: Dict[str, np.ndarray], 
                       output_dir: str = "data/processed"):
        """Save all embeddings to files."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        saved_files = {}
        
        for embedder_name, embeddings in all_embeddings.items():
            filepath = output_dir / f"{embedder_name}_embeddings.pkl"
            
            embedding_data = {
                'embeddings': embeddings,
                'embedder_name': embedder_name,
                'embedding_dim': embeddings.shape[1],
                'num_samples': embeddings.shape[0],
                'extraction_timestamp': pd.Timestamp.now().isoformat()
            }
            
            with open(filepath, 'wb') as f:
                pickle.dump(embedding_data, f)
            
            saved_files[embedder_name] = str(filepath)
            logger.info(f"✅ {embedder_name} embeddings saved to {filepath}")
        
        return saved_files

def main():
    """Main function for testing the multi-model pipeline."""
    
    print("🚀 Enhanced Multi-Model Embedding Pipeline")
    print("=" * 50)
    
    # Load processed data
    try:
        from data_formats import load_ml_data
        df, metadata = load_ml_data("data/processed/processed_reviews_professional.parquet")
        print(f"✅ Loaded {len(df)} processed reviews")
        
    except Exception as e:
        print(f"❌ Could not load processed data: {e}")
        print("Run professional_data_preparation.py first!")
        return
    
    # Initialize multi-model pipeline
    pipeline = MultiModelEmbeddingPipeline()
    
    # Extract embeddings from all models
    try:
        all_embeddings = pipeline.extract_all_embeddings(df)
        
        print(f"\n📊 Multi-Model Embedding Results:")
        total_features = 0
        for embedder_name, embeddings in all_embeddings.items():
            print(f"   {embedder_name}: {embeddings.shape}")
            total_features += embeddings.shape[1]
        
        print(f"   Total embedding features: {total_features}")
        
        # Combine embeddings
        combined_embeddings = pipeline.combine_embeddings(all_embeddings, method='concatenate')
        print(f"   Combined shape: {combined_embeddings.shape}")
        
        # Save all embeddings
        saved_files = pipeline.save_embeddings(all_embeddings)
        
        print(f"\n💾 Saved embedding files:")
        for name, filepath in saved_files.items():
            print(f"   {name}: {filepath}")
        
        print(f"\n🎯 Benefits of Multi-Model Approach:")
        print(f"   1. ✅ Robustness - Multiple models reduce single-point failures")
        print(f"   2. ✅ Complementary features - Different models capture different aspects")
        print(f"   3. ✅ Better generalization - Ensemble effect improves performance")
        print(f"   4. ✅ Domain adaptation - Can include domain-specific embeddings")
        
    except Exception as e:
        print(f"❌ Multi-model embedding extraction failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
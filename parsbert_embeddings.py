"""
ParsBERT Embeddings Extractor
=============================
Persian BERT model integration for extracting contextual embeddings.
Uses HuggingFace transformers library with ParsBERT model.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional
import logging
import pickle
from pathlib import Path

# HuggingFace transformers (will be optional import)
try:
    from transformers import AutoTokenizer, AutoModel
    import torch
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("Warning: transformers library not available. ParsBERT features will be disabled.")
    print("Install with: pip install transformers torch")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ParsBERTEmbedder:
    """
    ParsBERT embeddings extractor for Persian text.
    Provides contextual embeddings using pre-trained Persian BERT model.
    """
    
    def __init__(self, model_name: str = "HooshvareLab/bert-base-parsbert-uncased",
                 max_length: int = 128, batch_size: int = 16):
        
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("transformers library required for ParsBERT embeddings")
        
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize tokenizer and model
        self.tokenizer = None
        self.model = None
        self.is_loaded = False
        
        logger.info(f"✅ ParsBERT embedder initialized")
        logger.info(f"   Model: {model_name}")
        logger.info(f"   Max length: {max_length}")
        logger.info(f"   Device: {self.device}")
    
    def load_model(self):
        """Load ParsBERT model and tokenizer."""
        
        if self.is_loaded:
            return
        
        logger.info("🔄 Loading ParsBERT model...")
        
        try:
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            
            # Load model
            self.model = AutoModel.from_pretrained(self.model_name)
            self.model.to(self.device)
            self.model.eval()  # Set to evaluation mode
            
            self.is_loaded = True
            logger.info("✅ ParsBERT model loaded successfully")
            
        except Exception as e:
            logger.error(f"❌ Failed to load ParsBERT model: {e}")
            raise
    
    def encode_texts(self, texts: List[str]) -> np.ndarray:
        """
        Encode texts using ParsBERT to get contextual embeddings.
        
        Args:
            texts: List of Persian text strings
            
        Returns:
            numpy array of shape (n_texts, embedding_dim)
        """
        
        if not self.is_loaded:
            self.load_model()
        
        logger.info(f"🔄 Encoding {len(texts)} texts with ParsBERT...")
        
        all_embeddings = []
        
        # Process texts in batches
        for i in range(0, len(texts), self.batch_size):
            batch_texts = texts[i:i + self.batch_size]
            batch_embeddings = self._encode_batch(batch_texts)
            all_embeddings.extend(batch_embeddings)
            
            if (i // self.batch_size + 1) % 10 == 0:
                logger.info(f"   Processed {i + len(batch_texts)}/{len(texts)} texts...")
        
        embeddings_array = np.array(all_embeddings)
        logger.info(f"✅ ParsBERT embeddings extracted: shape {embeddings_array.shape}")
        
        return embeddings_array
    
    def _encode_batch(self, texts: List[str]) -> List[np.ndarray]:
        """Encode a batch of texts."""
        
        # Tokenize texts
        encoded = self.tokenizer(
            texts,
            add_special_tokens=True,
            max_length=self.max_length,
            truncation=True,
            padding=True,
            return_tensors='pt'
        )
        
        # Move to device
        input_ids = encoded['input_ids'].to(self.device)
        attention_mask = encoded['attention_mask'].to(self.device)
        
        # Get embeddings
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            
            # Use [CLS] token embedding as sentence representation
            cls_embeddings = outputs.last_hidden_state[:, 0, :]  # Shape: (batch_size, hidden_size)
            
            # Alternative: Use mean pooling of all tokens
            # masked_embeddings = outputs.last_hidden_state * attention_mask.unsqueeze(-1)
            # mean_embeddings = masked_embeddings.sum(dim=1) / attention_mask.sum(dim=1, keepdim=True)
        
        # Convert to numpy
        return cls_embeddings.cpu().numpy().tolist()
    
    def extract_embeddings(self, df: pd.DataFrame, 
                          text_column: str = 'cleaned_comment') -> np.ndarray:
        """
        Extract ParsBERT embeddings from DataFrame.
        
        Args:
            df: DataFrame containing text data
            text_column: Column name containing text to encode
            
        Returns:
            numpy array of embeddings
        """
        
        if text_column not in df.columns:
            raise ValueError(f"Text column '{text_column}' not found in DataFrame")
        
        # Get texts and handle missing values
        texts = df[text_column].fillna('').astype(str).tolist()
        
        # Extract embeddings
        embeddings = self.encode_texts(texts)
        
        return embeddings
    
    def save_embeddings(self, embeddings: np.ndarray, filepath: str,
                       metadata: Dict[str, Any] = None):
        """Save embeddings to file."""
        
        embedding_data = {
            'embeddings': embeddings,
            'model_name': self.model_name,
            'max_length': self.max_length,
            'embedding_dim': embeddings.shape[1] if len(embeddings.shape) > 1 else 0,
            'num_samples': embeddings.shape[0] if len(embeddings.shape) > 0 else 0,
            'metadata': metadata or {}
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(embedding_data, f)
        
        logger.info(f"✅ ParsBERT embeddings saved to {filepath}")
    
    def load_embeddings(self, filepath: str) -> tuple[np.ndarray, Dict[str, Any]]:
        """Load embeddings from file."""
        
        try:
            with open(filepath, 'rb') as f:
                embedding_data = pickle.load(f)
            
            embeddings = embedding_data['embeddings']
            metadata = embedding_data.get('metadata', {})
            
            logger.info(f"✅ ParsBERT embeddings loaded from {filepath}")
            logger.info(f"   Shape: {embeddings.shape}")
            
            return embeddings, metadata
            
        except Exception as e:
            logger.error(f"❌ Failed to load embeddings: {e}")
            raise

class MockParsBERTEmbedder:
    """
    Mock ParsBERT embedder for when transformers is not available.
    Generates random embeddings for testing purposes.
    """
    
    def __init__(self, embedding_dim: int = 768, **kwargs):
        self.embedding_dim = embedding_dim
        logger.warning("⚠️ Using mock ParsBERT embedder (transformers not available)")
    
    def extract_embeddings(self, df: pd.DataFrame, 
                          text_column: str = 'cleaned_comment') -> np.ndarray:
        """Generate random embeddings for testing."""
        
        if text_column not in df.columns:
            raise ValueError(f"Text column '{text_column}' not found in DataFrame")
        
        num_samples = len(df)
        
        # Generate random embeddings (for testing only)
        embeddings = np.random.randn(num_samples, self.embedding_dim).astype(np.float32)
        
        logger.warning(f"⚠️ Generated mock embeddings: shape {embeddings.shape}")
        return embeddings
    
    def save_embeddings(self, embeddings: np.ndarray, filepath: str,
                       metadata: Dict[str, Any] = None):
        """Save mock embeddings."""
        
        embedding_data = {
            'embeddings': embeddings,
            'model_name': 'mock_parsbert',
            'embedding_dim': embeddings.shape[1],
            'num_samples': embeddings.shape[0],
            'metadata': metadata or {},
            'is_mock': True
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(embedding_data, f)
        
        logger.info(f"✅ Mock ParsBERT embeddings saved to {filepath}")

def get_embedder(use_mock: bool = None, **kwargs) -> 'ParsBERTEmbedder | MockParsBERTEmbedder':
    """
    Get appropriate embedder based on availability.
    
    Args:
        use_mock: Force use of mock embedder
        **kwargs: Arguments for embedder initialization
        
    Returns:
        ParsBERTEmbedder or MockParsBERTEmbedder
    """
    
    if use_mock or not TRANSFORMERS_AVAILABLE:
        return MockParsBERTEmbedder(**kwargs)
    else:
        return ParsBERTEmbedder(**kwargs)

def main():
    """Main function for standalone testing."""
    
    print("🚀 ParsBERT Embeddings Extractor")
    print("=" * 40)
    
    # Load processed data
    try:
        from data_formats import load_ml_data
        df, metadata = load_ml_data("data/processed/processed_reviews_professional.parquet")
        print(f"✅ Loaded {len(df)} processed reviews")
        
    except Exception as e:
        print(f"❌ Could not load processed data: {e}")
        print("Run professional_data_preparation.py first!")
        return
    
    # Initialize embedder
    print(f"\n🔄 Initializing ParsBERT embedder...")
    embedder = get_embedder()
    
    # Extract embeddings
    try:
        embeddings = embedder.extract_embeddings(df, 'cleaned_comment')
        
        print(f"\n📊 ParsBERT Embedding Results:")
        print(f"   Embeddings shape: {embeddings.shape}")
        print(f"   Embedding dimension: {embeddings.shape[1]}")
        print(f"   Number of samples: {embeddings.shape[0]}")
        
        # Save embeddings
        print(f"\n💾 Saving embeddings...")
        output_path = "data/processed/parsbert_embeddings.pkl"
        
        embedder.save_embeddings(
            embeddings, 
            output_path,
            metadata={'source_data': 'processed_reviews_professional.parquet'}
        )
        
        print(f"✅ ParsBERT embeddings saved to: {output_path}")
        
        print(f"\n🎯 Next Steps:")
        print(f"   1. Combine ParsBERT embeddings with traditional features")
        print(f"   2. Use embeddings as input to CNN-BiLSTM model")
        print(f"   3. Consider fine-tuning ParsBERT for fake review detection")
        
    except Exception as e:
        print(f"❌ ParsBERT embedding extraction failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
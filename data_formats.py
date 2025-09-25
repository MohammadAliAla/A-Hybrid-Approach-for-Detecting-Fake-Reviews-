"""
Professional Data Formats Handler
=================================
Supports multiple data formats optimized for machine learning pipelines.
Parquet is preferred for ML workflows due to better compression and speed.
"""

import pandas as pd
import json
import pickle
from pathlib import Path
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)

class DataFormatHandler:
    """Handles multiple data formats for professional ML pipelines."""
    
    def __init__(self):
        self.supported_formats = {
            'parquet': self._save_parquet,
            'hdf5': self._save_hdf5, 
            'pickle': self._save_pickle,
            'csv': self._save_csv,
            'json': self._save_json  # Keep for compatibility
        }
        
    def save_data(self, df: pd.DataFrame, base_path: str, 
                  formats: list = ['parquet', 'csv'], 
                  metadata: Dict[Any, Any] = None) -> Dict[str, str]:
        """
        Save data in multiple professional formats.
        
        Args:
            df: DataFrame to save
            base_path: Base file path (without extension)
            formats: List of formats to save in
            metadata: Additional metadata to include
            
        Returns:
            Dict mapping format -> saved file path
        """
        saved_files = {}
        
        for fmt in formats:
            if fmt in self.supported_formats:
                try:
                    file_path = self.supported_formats[fmt](df, base_path, metadata)
                    saved_files[fmt] = file_path
                    logger.info(f"✅ Saved {fmt.upper()}: {file_path}")
                except Exception as e:
                    logger.error(f"❌ Failed to save {fmt}: {e}")
            else:
                logger.warning(f"⚠️ Unsupported format: {fmt}")
                
        return saved_files
    
    def _save_parquet(self, df: pd.DataFrame, base_path: str, metadata: Dict = None) -> str:
        """Save as Parquet - BEST for ML pipelines (fast, compressed, preserves types)."""
        file_path = f"{base_path}.parquet"
        
        # Add metadata as columns (Parquet doesn't support arbitrary metadata well)
        if metadata:
            for key, value in metadata.items():
                if key not in df.columns:
                    df[f'meta_{key}'] = str(value)
        
        df.to_parquet(file_path, engine='fastparquet', compression='snappy')
        return file_path
    
    def _save_hdf5(self, df: pd.DataFrame, base_path: str, metadata: Dict = None) -> str:
        """Save as HDF5 - Great for large datasets with metadata."""
        file_path = f"{base_path}.h5"
        
        with pd.HDFStore(file_path, mode='w') as store:
            store.put('data', df, format='table', data_columns=True)
            if metadata:
                store.get_storer('data').attrs.metadata = metadata
                
        return file_path
    
    def _save_pickle(self, df: pd.DataFrame, base_path: str, metadata: Dict = None) -> str:
        """Save as Pickle - Preserves all Python objects exactly."""
        file_path = f"{base_path}.pkl"
        
        data_package = {
            'dataframe': df,
            'metadata': metadata or {}
        }
        
        with open(file_path, 'wb') as f:
            pickle.dump(data_package, f, protocol=pickle.HIGHEST_PROTOCOL)
            
        return file_path
    
    def _save_csv(self, df: pd.DataFrame, base_path: str, metadata: Dict = None) -> str:
        """Save as CSV - Universal compatibility."""
        file_path = f"{base_path}.csv"
        df.to_csv(file_path, index=False, encoding='utf-8-sig')
        
        # Save metadata separately
        if metadata:
            meta_path = f"{base_path}_metadata.json"
            with open(meta_path, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, ensure_ascii=False, indent=2)
                
        return file_path
    
    def _save_json(self, df: pd.DataFrame, base_path: str, metadata: Dict = None) -> str:
        """Save as JSON - Keep for compatibility with existing code."""
        file_path = f"{base_path}.json"
        
        output_data = {
            "result": df.to_dict(orient='records'),
            "metadata": metadata or {}
        }
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
            
        return file_path
    
    def load_data(self, file_path: str) -> tuple[pd.DataFrame, Dict]:
        """Load data from any supported format."""
        path = Path(file_path)
        ext = path.suffix.lower()
        
        if ext == '.parquet':
            return self._load_parquet(file_path)
        elif ext == '.h5':
            return self._load_hdf5(file_path)  
        elif ext == '.pkl':
            return self._load_pickle(file_path)
        elif ext == '.csv':
            return self._load_csv(file_path)
        elif ext == '.json':
            return self._load_json(file_path)
        else:
            raise ValueError(f"Unsupported file format: {ext}")
    
    def _load_parquet(self, file_path: str) -> tuple[pd.DataFrame, Dict]:
        """Load Parquet file."""
        df = pd.read_parquet(file_path)
        
        # Extract metadata from meta_ columns
        metadata = {}
        meta_cols = [col for col in df.columns if col.startswith('meta_')]
        for col in meta_cols:
            key = col.replace('meta_', '')
            metadata[key] = df[col].iloc[0] if len(df) > 0 else None
            df = df.drop(columns=[col])
            
        return df, metadata
    
    def _load_hdf5(self, file_path: str) -> tuple[pd.DataFrame, Dict]:
        """Load HDF5 file."""
        with pd.HDFStore(file_path, mode='r') as store:
            df = store.get('data')
            metadata = getattr(store.get_storer('data').attrs, 'metadata', {})
        return df, metadata
    
    def _load_pickle(self, file_path: str) -> tuple[pd.DataFrame, Dict]:
        """Load Pickle file."""
        with open(file_path, 'rb') as f:
            data_package = pickle.load(f)
        return data_package['dataframe'], data_package.get('metadata', {})
    
    def _load_csv(self, file_path: str) -> tuple[pd.DataFrame, Dict]:
        """Load CSV file."""
        df = pd.read_csv(file_path, encoding='utf-8-sig')
        
        # Try to load metadata
        metadata = {}
        meta_path = file_path.replace('.csv', '_metadata.json')
        if Path(meta_path).exists():
            with open(meta_path, 'r', encoding='utf-8') as f:
                metadata = json.load(f)
                
        return df, metadata
    
    def _load_json(self, file_path: str) -> tuple[pd.DataFrame, Dict]:
        """Load JSON file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        if 'result' in data:
            df = pd.DataFrame(data['result'])
            metadata = data.get('metadata', {})
        else:
            df = pd.DataFrame(data)
            metadata = {}
            
        return df, metadata

# Convenience functions
def save_ml_data(df: pd.DataFrame, name: str, output_dir: str = "data/processed") -> Dict[str, str]:
    """
    Save data in ML-optimized formats.
    
    Args:
        df: DataFrame to save
        name: Base name for files
        output_dir: Output directory
        
    Returns:
        Dict of saved file paths
    """
    from pathlib import Path
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    handler = DataFormatHandler()
    base_path = f"{output_dir}/{name}"
    
    # Save in professional formats
    return handler.save_data(
        df, 
        base_path, 
        formats=['parquet', 'csv'],  # Parquet for ML, CSV for compatibility
        metadata={
            'created_by': 'Persian Fake Review Detection',
            'format_version': '1.0',
            'description': f'Processed review data: {name}'
        }
    )

def load_ml_data(file_path: str) -> tuple[pd.DataFrame, Dict]:
    """Load data from any supported format."""
    handler = DataFormatHandler()
    return handler.load_data(file_path)
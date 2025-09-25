"""
Data Collection Module for Persian Fake Review Detection
========================================================
This module orchestrates data collection from multiple sources and feeds 
into the existing preprocessing pipeline.
"""

import pandas as pd
import json
import os
from datetime import datetime
from typing import List, Dict, Any
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataCollector:
    """Main class for collecting and consolidating Persian review data."""
    
    def __init__(self, output_dir: str = "data"):
        self.output_dir = output_dir
        self.ensure_directories()
        
    def ensure_directories(self):
        """Create necessary directories."""
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(f"{self.output_dir}/raw", exist_ok=True)
        os.makedirs(f"{self.output_dir}/processed", exist_ok=True)
        os.makedirs(f"{self.output_dir}/external", exist_ok=True)
        
    def collect_all_sources(self) -> pd.DataFrame:
        """Collect data from all available sources."""
        logger.info("Starting data collection from all sources...")
        
        all_data = []
        
        # 1. Load existing DigiComm data if available
        digicomm_data = self.load_existing_digicomm()
        if digicomm_data is not None:
            all_data.append(digicomm_data)
            logger.info(f"Loaded {len(digicomm_data)} reviews from DigiComm")
            
        # 2. Load external datasets
        external_data = self.load_external_datasets()
        if external_data is not None:
            all_data.append(external_data)
            logger.info(f"Loaded {len(external_data)} reviews from external datasets")
            
        # 3. Simple web scraping (optional, time-permitting)
        # scraped_data = self.simple_scraping()
        # if scraped_data is not None:
        #     all_data.append(scraped_data)
        
        if all_data:
            combined_df = pd.concat(all_data, ignore_index=True)
            logger.info(f"Total combined reviews: {len(combined_df)}")
            return self.standardize_format(combined_df)
        else:
            logger.warning("No data collected from any source!")
            return pd.DataFrame()
    
    def load_existing_digicomm(self) -> pd.DataFrame:
        """Load the existing DigiCommjson.json file."""
        json_file_path = 'DigiCommjson.json'
        
        try:
            with open(json_file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
            if "result" in data and isinstance(data["result"], list):
                df = pd.DataFrame(data["result"])
                df['source'] = 'digicomm'
                df['collection_date'] = datetime.now().isoformat()
                return df
            else:
                logger.warning(f"DigiComm file structure not as expected")
                return None
                
        except FileNotFoundError:
            logger.info("DigiCommjson.json not found - will proceed with other sources")
            return None
        except Exception as e:
            logger.error(f"Error loading DigiComm data: {e}")
            return None
    
    def load_external_datasets(self) -> pd.DataFrame:
        """Load external Persian review datasets."""
        # This will be implemented to load known Persian datasets
        # For now, create sample structure
        logger.info("Checking for external Persian review datasets...")
        
        external_files = [
            f"{self.output_dir}/external/digikala_sample.json",
            f"{self.output_dir}/external/persian_reviews_1.json",
            f"{self.output_dir}/external/persian_reviews_2.csv",
        ]
        
        external_data = []
        for file_path in external_files:
            if os.path.exists(file_path):
                try:
                    if file_path.endswith('.json'):
                        with open(file_path, 'r', encoding='utf-8') as f:
                            data = json.load(f)
                        # Handle both direct list and 'result' key structure
                        if isinstance(data, list):
                            df = pd.DataFrame(data)
                        elif 'result' in data and isinstance(data['result'], list):
                            df = pd.DataFrame(data['result'])
                        else:
                            logger.warning(f"Unexpected JSON structure in {file_path}")
                            continue
                    else:  # CSV
                        df = pd.read_csv(file_path, encoding='utf-8')
                    
                    df['source'] = os.path.basename(file_path)
                    external_data.append(df)
                    logger.info(f"Loaded {len(df)} reviews from {file_path}")
                    
                except Exception as e:
                    logger.error(f"Error loading {file_path}: {e}")
        
        if external_data:
            return pd.concat(external_data, ignore_index=True)
        else:
            logger.info("No external datasets found")
            return None
    
    def standardize_format(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize the format to match existing preprocessing pipeline."""
        
        # Ensure required columns exist
        required_columns = ['product_id', 'confirmed_at', 'comment']
        
        for col in required_columns:
            if col not in df.columns:
                if col == 'product_id':
                    df[col] = range(len(df))  # Generate IDs
                elif col == 'confirmed_at':
                    df[col] = datetime.now().isoformat()  # Default timestamp
                elif col == 'comment':
                    # Try common alternatives
                    for alt in ['review', 'text', 'content', 'message']:
                        if alt in df.columns:
                            df[col] = df[alt]
                            break
                    else:
                        logger.error("No comment/text column found!")
                        return pd.DataFrame()
        
        # Keep only required columns plus metadata
        keep_cols = required_columns + ['source']
        if 'collection_date' in df.columns:
            keep_cols.append('collection_date')
            
        df_clean = df[keep_cols].copy()
        
        # Remove duplicates based on comment text
        initial_count = len(df_clean)
        df_clean = df_clean.drop_duplicates(subset=['comment'])
        final_count = len(df_clean)
        
        if initial_count != final_count:
            logger.info(f"Removed {initial_count - final_count} duplicate reviews")
            
        return df_clean
    
    def save_consolidated_data(self, df: pd.DataFrame) -> str:
        """Save the consolidated data in format compatible with existing pipeline."""
        
        if df.empty:
            logger.error("No data to save!")
            return None
            
        # Save in DigiComm format for compatibility with existing preprocessing
        output_path = 'DigiCommjson_consolidated.json'
        
        # Convert to the expected format
        output_data = {
            "result": df.to_dict(orient='records'),
            "metadata": {
                "total_reviews": len(df),
                "sources": df['source'].value_counts().to_dict() if 'source' in df.columns else {},
                "collection_timestamp": datetime.now().isoformat()
            }
        }
        
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(output_data, f, ensure_ascii=False, indent=2)
            
            logger.info(f"Consolidated data saved to {output_path}")
            logger.info(f"Total reviews: {len(df)}")
            
            if 'source' in df.columns:
                logger.info("Source distribution:")
                for source, count in df['source'].value_counts().items():
                    logger.info(f"  {source}: {count} reviews")
                    
            return output_path
            
        except Exception as e:
            logger.error(f"Error saving consolidated data: {e}")
            return None

def main():
    """Main function for standalone execution."""
    collector = DataCollector()
    
    # Collect all data
    df = collector.collect_all_sources()
    
    if not df.empty:
        # Save consolidated data
        output_file = collector.save_consolidated_data(df)
        
        if output_file:
            print(f"\n✅ Data collection completed!")
            print(f"📁 Consolidated data saved to: {output_file}")
            print(f"📊 Total reviews collected: {len(df)}")
            print(f"\n🚀 Next step: Run your existing Data Preparation.py with the consolidated data")
            print(f"   Just update the json_file_path to '{output_file}'")
        else:
            print("❌ Failed to save consolidated data")
    else:
        print("❌ No data collected from any source")

if __name__ == "__main__":
    main()
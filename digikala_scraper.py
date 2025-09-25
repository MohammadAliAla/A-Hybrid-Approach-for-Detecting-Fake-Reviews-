"""
Simple Digikala Review Scraper
==============================
A focused scraper for collecting Persian product reviews from Digikala.
This is designed to be lightweight and fast for thesis timeline constraints.
"""

import requests
import json
import pandas as pd
import time
import random
import os
from datetime import datetime
from typing import List, Dict, Optional
import logging
from urllib.parse import urljoin

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DigikalaReviewScraper:
    """Simple scraper for Digikala product reviews."""
    
    def __init__(self):
        self.base_url = "https://www.digikala.com"
        self.session = requests.Session()
        
        # Set headers to mimic browser behavior
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
            'Accept': 'application/json, text/plain, */*',
            'Accept-Language': 'fa-IR,fa;q=0.9,en;q=0.8',
            'Accept-Encoding': 'gzip, deflate, br',
            'Connection': 'keep-alive',
        })
        
        self.collected_reviews = []
        
    def get_product_reviews_api(self, product_id: str, max_pages: int = 3) -> List[Dict]:
        """
        Collect reviews using Digikala's API endpoints.
        This is more reliable than HTML scraping.
        """
        reviews = []
        
        for page in range(1, max_pages + 1):
            try:
                # Digikala API endpoint for reviews
                api_url = f"https://api.digikala.com/v1/product/{product_id}/reviews/?page={page}"
                
                response = self.session.get(api_url, timeout=10)
                
                if response.status_code == 200:
                    data = response.json()
                    
                    if 'data' in data and 'comments' in data['data']:
                        page_reviews = data['data']['comments']
                        
                        for review in page_reviews:
                            processed_review = self.process_review_data(review, product_id)
                            if processed_review:
                                reviews.append(processed_review)
                        
                        logger.info(f"Collected {len(page_reviews)} reviews from page {page} of product {product_id}")
                        
                        # If no more reviews, break
                        if len(page_reviews) == 0:
                            break
                    else:
                        logger.info(f"No more reviews found for product {product_id} on page {page}")
                        break
                        
                else:
                    logger.warning(f"Failed to get reviews for product {product_id}, page {page}. Status: {response.status_code}")
                    
                # Be respectful - add delay between requests
                time.sleep(random.uniform(1, 3))
                
            except Exception as e:
                logger.error(f"Error collecting reviews for product {product_id}, page {page}: {e}")
                continue
                
        return reviews
    
    def process_review_data(self, review_data: Dict, product_id: str) -> Optional[Dict]:
        """Process raw review data into standardized format."""
        try:
            # Extract key fields
            comment = review_data.get('body', '').strip()
            
            # Skip if no comment text
            if not comment or len(comment) < 10:
                return None
                
            processed = {
                'product_id': product_id,
                'comment': comment,
                'confirmed_at': review_data.get('created_at', datetime.now().isoformat()),
                'rating': review_data.get('rate', 0),
                'user_id': review_data.get('user_id', ''),
                'helpful_count': review_data.get('helpful_count', 0),
                'source': 'digikala_api',
                'collection_date': datetime.now().isoformat(),
                'review_id': review_data.get('id', ''),
            }
            
            return processed
            
        except Exception as e:
            logger.error(f"Error processing review data: {e}")
            return None
    
    def scrape_popular_products(self, num_products: int = 10, reviews_per_product: int = 50) -> List[Dict]:
        """Scrape reviews from popular products to get diverse data."""
        
        # Popular product IDs from different categories (these would need to be updated with real IDs)
        popular_products = [
            "123456",  # Sample phone
            "234567",  # Sample laptop
            "345678",  # Sample book
            "456789",  # Sample clothing
            "567890",  # Sample home appliance
            # Add more real product IDs here
        ]
        
        all_reviews = []
        
        for i, product_id in enumerate(popular_products[:num_products]):
            logger.info(f"Scraping product {i+1}/{num_products}: {product_id}")
            
            # Calculate pages needed (assuming ~20 reviews per page)
            max_pages = min(3, (reviews_per_product // 20) + 1)
            
            product_reviews = self.get_product_reviews_api(product_id, max_pages)
            all_reviews.extend(product_reviews)
            
            logger.info(f"Collected {len(product_reviews)} reviews from product {product_id}")
            
            # Longer delay between products
            time.sleep(random.uniform(3, 6))
            
        return all_reviews
    
    def save_scraped_data(self, reviews: List[Dict], filename: str = None) -> str:
        """Save scraped reviews to JSON file."""
        
        if not reviews:
            logger.warning("No reviews to save!")
            return None
            
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"data/raw/digikala_scraped_{timestamp}.json"
            
        # Create directory if it doesn't exist
        import os
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        
        # Format data similar to DigiComm structure
        output_data = {
            "result": reviews,
            "metadata": {
                "total_reviews": len(reviews),
                "collection_timestamp": datetime.now().isoformat(),
                "source": "digikala_api_scraper",
                "products_scraped": len(set(r['product_id'] for r in reviews))
            }
        }
        
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(output_data, f, ensure_ascii=False, indent=2)
                
            logger.info(f"Scraped data saved to {filename}")
            logger.info(f"Total reviews: {len(reviews)}")
            
            return filename
            
        except Exception as e:
            logger.error(f"Error saving scraped data: {e}")
            return None

def create_sample_dataset():
    """
    Create a sample dataset for testing when actual scraping isn't possible.
    This simulates the structure you'd get from real scraping.
    """
    
    sample_reviews = [
        {
            "product_id": "sample_001",
            "comment": "این محصول واقعا عالیه و کیفیتش فوق العاده است. به همه پیشنهاد می‌کنم",
            "confirmed_at": "2024-01-15T10:30:00",
            "rating": 5,
            "user_id": "user_001",
            "helpful_count": 12,
            "source": "digikala_sample",
            "collection_date": datetime.now().isoformat(),
            "review_id": "rev_001"
        },
        {
            "product_id": "sample_001", 
            "comment": "متاسفانه این کالا اصلا انتظاراتم رو برآورده نکرد و کیفیتش پایینه",
            "confirmed_at": "2024-01-16T14:20:00",
            "rating": 2,
            "user_id": "user_002", 
            "helpful_count": 8,
            "source": "digikala_sample",
            "collection_date": datetime.now().isoformat(),
            "review_id": "rev_002"
        },
        {
            "product_id": "sample_002",
            "comment": "خرید خوبی بود، قیمت مناسب و کیفیت قابل قبول",
            "confirmed_at": "2024-01-17T09:15:00", 
            "rating": 4,
            "user_id": "user_003",
            "helpful_count": 5,
            "source": "digikala_sample",
            "collection_date": datetime.now().isoformat(),
            "review_id": "rev_003"
        }
    ]
    
    # Save sample data
    sample_file = "data/external/digikala_sample.json"
    os.makedirs(os.path.dirname(sample_file), exist_ok=True)
    
    output_data = {
        "result": sample_reviews,
        "metadata": {
            "total_reviews": len(sample_reviews),
            "collection_timestamp": datetime.now().isoformat(),
            "source": "sample_data_for_testing"
        }
    }
    
    with open(sample_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
        
    logger.info(f"Sample dataset created at {sample_file}")
    return sample_file

def main():
    """Main function for standalone execution."""
    
    print("🚀 Starting Digikala Review Scraper...")
    
    # For thesis timeline constraints, start with sample data
    print("Creating sample dataset for testing...")
    sample_file = create_sample_dataset()
    
    # Uncomment below for real scraping (when you have time and proper setup)
    # scraper = DigikalaReviewScraper()
    # reviews = scraper.scrape_popular_products(num_products=5, reviews_per_product=30)
    # if reviews:
    #     saved_file = scraper.save_scraped_data(reviews)
    #     print(f"✅ Scraping completed! Data saved to: {saved_file}")
    # else:
    #     print("❌ No reviews collected")
    
    print("✅ Sample data ready for integration with data_collection.py")

if __name__ == "__main__":
    main()
"""
Configuration Handler
====================
Loads and manages configuration files for the fake review detection system.
Supports YAML configuration files for better maintainability.
"""

import yaml
import json
from pathlib import Path
from typing import Dict, List, Any
import logging

logger = logging.getLogger(__name__)

class ConfigHandler:
    """Handles loading and managing configuration files."""
    
    def __init__(self, config_dir: str = "config"):
        self.config_dir = Path(config_dir)
        self.config_dir.mkdir(exist_ok=True)
        
        # Cache for loaded configs
        self._cache = {}
        
    def load_suspicious_phrases(self) -> Dict[str, Any]:
        """Load suspicious phrases configuration."""
        config_path = self.config_dir / "suspicious_phrases.yaml"
        
        if not config_path.exists():
            logger.warning(f"Suspicious phrases config not found: {config_path}")
            return self._get_default_suspicious_phrases()
            
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            
            # Validate config structure
            if not self._validate_suspicious_phrases_config(config):
                logger.error("Invalid suspicious phrases configuration")
                return self._get_default_suspicious_phrases()
                
            logger.info(f"✅ Loaded suspicious phrases config from {config_path}")
            return config
            
        except Exception as e:
            logger.error(f"Failed to load suspicious phrases config: {e}")
            return self._get_default_suspicious_phrases()
    
    def _validate_suspicious_phrases_config(self, config: Dict) -> bool:
        """Validate the structure of suspicious phrases configuration."""
        required_keys = ['phrase_weights', 'detection_settings']
        
        for key in required_keys:
            if key not in config:
                logger.error(f"Missing required config key: {key}")
                return False
                
        return True
    
    def _get_default_suspicious_phrases(self) -> Dict[str, Any]:
        """Return default suspicious phrases configuration."""
        return {
            "version": "1.0",
            "description": "Default Persian suspicious phrases",
            "emotional_exaggeration": {
                "positive": ["واقعاااا", "بی نظیره", "فوق العادست"],
                "negative": ["فاجعه هست", "افتضاح هست"]
            },
            "marketing_language": ["شاید باورتون نشه", "باورنکردنی", "اصلا امکان نداره"],
            "phrase_weights": {
                "emotional_exaggeration": 2.0,
                "marketing_language": 1.5,
                "personal_stories": 1.5,
                "technical_complaints": 1.2,
                "business_focus": 1.3,
                "suspicious_closings": 0.8,
                "product_specific": 1.0
            },
            "detection_settings": {
                "fake_threshold": 2.5,
                "min_phrase_length": 3,
                "max_word_repetition_ratio": 0.3
            }
        }
    
    def get_all_suspicious_phrases(self) -> List[str]:
        """Get all suspicious phrases as a flat list with their weights."""
        config = self.load_suspicious_phrases()
        phrases_with_weights = []
        
        # Get phrase weights
        weights = config.get('phrase_weights', {})
        
        # Extract phrases from all categories
        for key, value in config.items():
            if key in ['version', 'description', 'last_updated', 'phrase_weights', 'detection_settings']:
                continue
                
            weight = weights.get(key, 1.0)
            
            if isinstance(value, dict):
                # Handle nested categories (like emotional_exaggeration)
                for subkey, phrases in value.items():
                    if isinstance(phrases, list):
                        for phrase in phrases:
                            phrases_with_weights.append((phrase, weight))
            elif isinstance(value, list):
                # Handle direct lists
                for phrase in value:
                    phrases_with_weights.append((phrase, weight))
                    
        return phrases_with_weights
    
    def get_detection_settings(self) -> Dict[str, Any]:
        """Get detection settings."""
        config = self.load_suspicious_phrases()
        return config.get('detection_settings', {
            'fake_threshold': 2.5,
            'min_phrase_length': 3,
            'max_word_repetition_ratio': 0.3
        })
    
    def save_config_template(self):
        """Save a template configuration file."""
        template_path = self.config_dir / "suspicious_phrases_template.yaml"
        
        template = {
            "version": "1.0",
            "description": "Template for suspicious phrases configuration",
            "emotional_exaggeration": {
                "positive": ["Add positive emotional phrases here"],
                "negative": ["Add negative emotional phrases here"]
            },
            "marketing_language": ["Add marketing-style phrases here"],
            "phrase_weights": {
                "emotional_exaggeration": 2.0,
                "marketing_language": 1.5
            },
            "detection_settings": {
                "fake_threshold": 2.5,
                "min_phrase_length": 3,
                "max_word_repetition_ratio": 0.3
            }
        }
        
        try:
            with open(template_path, 'w', encoding='utf-8') as f:
                yaml.dump(template, f, allow_unicode=True, default_flow_style=False)
            logger.info(f"✅ Configuration template saved to {template_path}")
        except Exception as e:
            logger.error(f"Failed to save configuration template: {e}")

class SuspiciousPhraseDetector:
    """Enhanced suspicious phrase detector using configuration files."""
    
    def __init__(self, config_handler: ConfigHandler = None):
        self.config_handler = config_handler or ConfigHandler()
        self.phrases_with_weights = self.config_handler.get_all_suspicious_phrases()
        self.settings = self.config_handler.get_detection_settings()
        
        logger.info(f"✅ Loaded {len(self.phrases_with_weights)} suspicious phrases from config")
    
    def calculate_suspicion_score(self, text: str) -> float:
        """Calculate suspicion score based on configured phrases."""
        if not text:
            return 0.0
            
        score = 0.0
        
        # Check for suspicious phrases
        for phrase, weight in self.phrases_with_weights:
            if phrase in text:
                score += weight
                logger.debug(f"Found suspicious phrase: '{phrase}' (weight: {weight})")
        
        return score
    
    def is_fake(self, text: str, sentiment_label: str = None, rating: int = None) -> tuple[bool, float]:
        """
        Determine if review is fake based on suspicious phrases and other factors.
        
        Returns:
            tuple: (is_fake: bool, confidence_score: float)
        """
        score = self.calculate_suspicion_score(text)
        
        # Additional scoring based on your original logic
        if sentiment_label and rating:
            # Emotional exaggeration bonus
            if sentiment_label == "positive" and rating == 5:
                if any(phrase in text for phrase, _ in self.phrases_with_weights[:5]):  # Top emotional phrases
                    score += 2.0
            elif sentiment_label == "negative" and rating == 1:
                if any(phrase in text for phrase, _ in self.phrases_with_weights[:5]):
                    score += 2.0
        
        # Word repetition analysis
        words = text.split()
        if len(words) > 5:
            word_freq = {}
            for word in words:
                if len(word) > self.settings['min_phrase_length']:
                    word_freq[word] = word_freq.get(word, 0) + 1
            
            max_freq = max(word_freq.values()) if word_freq else 0
            if max_freq > len(words) * self.settings['max_word_repetition_ratio']:
                score += 1.0
        
        # Length-based scoring
        word_count = len(words)
        if word_count < 8 or word_count > 150:
            score += 1.0
            
        is_fake = score >= self.settings['fake_threshold']
        return is_fake, score

# Convenience function for existing code compatibility
def load_suspicious_phrases() -> List[str]:
    """Load suspicious phrases as a simple list (for backward compatibility)."""
    handler = ConfigHandler()
    phrases_with_weights = handler.get_all_suspicious_phrases()
    return [phrase for phrase, _ in phrases_with_weights]
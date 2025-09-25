# WARP.md

This file provides guidance to WARP (warp.dev) when working with code in this repository.

## Project Overview

A machine learning project focused on detecting fake reviews in Persian text using a hybrid ensemble approach. 
The project processes imbalanced Persian product review data and implements text preprocessing, sentiment analysis, 
and fake review detection algorithms.

## Architecture

### Core Components

1. **Data Preparation Pipeline** (`Data Preparation.py`)
   - Persian text preprocessing using Hazm library
   - Text normalization and cleaning
   - Sentiment analysis using keyword-based approach
   - Feature extraction with rule-based fake review detection
   - Data export to JSON and CSV formats

2. **Persian NLP Stack**
   - **Hazm**: Persian text processing library for tokenization, lemmatization, and POS tagging
   - **NLTK**: Additional NLP utilities
   - Text normalization includes Arabic-to-Persian character conversion and ZWNJ handling
   - Persian stopwords filtering and stemming

3. **Detection Models**
   - Dummy sentiment analyzer using keyword matching
   - Rule-based fake review detector with suspicious phrase patterns
   - Scoring system based on text length, emotional exaggeration, and linguistic patterns

### Data Flow

```
Raw JSON Data (DigiCommjson.json) 
→ Text Preprocessing 
→ Sentiment Analysis 
→ Fake Review Detection 
→ Labeled Output (processed_comments_with_labels.json/csv)
```

## Common Commands

### Environment Setup
```powershell
# Install Python dependencies (create requirements.txt if needed)
pip install pandas numpy hazm nltk

# Download required NLTK data
python -c "import nltk; nltk.download('stopwords'); nltk.download('averaged_perceptron_tagger')"
```

### Running the Pipeline
```powershell
# Run the main data preparation script
python "Data Preparation.py"

# Check for required input file
Test-Path "DigiCommjson.json"

# Verify output files
Get-ChildItem "processed_comments_with_labels.*"
```

### Data Analysis
```powershell
# Check data distribution
python -c "import pandas as pd; df = pd.read_csv('processed_comments_with_labels.csv'); 
print(df['is_fake_text'].value_counts())"
```

## Development Notes

### Data Requirements
- Input data must be in JSON format with structure: `{"result": [...]}`
- Required columns: `product_id`, `confirmed_at`, `comment`
- Input file should be named `DigiCommjson.json`

### Persian Text Processing
- Handles Arabic-to-Persian character normalization
- Removes Persian zero-width non-joiner (ZWNJ) characters  
- Applies Persian lemmatization and stopword removal
- Custom rules for identifying fake review patterns in Persian

### Model Architecture
- Uses rule-based approach with placeholder for ML models
- Sentiment scoring: positive/negative/neutral classification
- Fake detection based on linguistic patterns, text length, and suspicious phrases
- Configurable thresholds for classification decisions

### Extension Points
- Replace dummy models with trained ML classifiers (sklearn, Keras/TensorFlow)
- Add feature engineering for advanced text analysis
- Implement cross-validation and model evaluation metrics
- Integrate with real-time review processing systems

## File Structure Expectations

```
├── Data Preparation.py         # Main processing pipeline
├── DigiCommjson.json          # Input data (not in repo)
├── resources/                 # Hazm models (optional)
│   └── postagger.model
├── processed_comments_with_labels.json  # Output data
└── processed_comments_with_labels.csv   # Output data (CSV format)
```

## Persian Language Considerations

This project specifically handles Persian text with:
- Bidirectional text processing
- Persian calendar date handling
- Cultural context in review patterns
- Persian-specific suspicious phrase detection
- Hazm library integration for accurate Persian NLP

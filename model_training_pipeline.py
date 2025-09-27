"""
Complete Model Training Pipeline
===============================
Integrates the 1,222-dimensional feature space with the hybrid CNN-BiLSTM model.
Includes data loading, preprocessing, training, evaluation, and results visualization.

Features:
- Integration with ultimate feature pipeline
- PU learning support for semi-supervised training
- Comprehensive evaluation metrics for imbalanced datasets
- SMOTE for handling class imbalance
- Model explainability with SHAP/LIME
- Production-ready model saving and loading
"""

import torch
import torch.nn as nn
import torch.utils.data as data
import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional
import logging
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Import our modules
try:
    from hybrid_cnn_bilstm_model import HybridCNNBiLSTM, HybridModelTrainer
    from ultimate_feature_pipeline import UltimateFeaturePipeline
    from data_formats import load_ml_data
except ImportError as e:
    print(f"Warning: Could not import some modules: {e}")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ReviewDataset(data.Dataset):
    """
    PyTorch Dataset for Persian fake review data with 1,222-dimensional features.
    """
    
    def __init__(self, features: np.ndarray, labels: np.ndarray, transform=None):
        """
        Args:
            features: Feature matrix (n_samples, 1222)
            labels: Labels (n_samples,) where 1=fake, 0=real
            transform: Optional transform to be applied
        """
        self.features = torch.FloatTensor(features)
        self.labels = torch.LongTensor(labels)
        self.transform = transform
        
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        sample = self.features[idx]
        label = self.labels[idx]
        
        if self.transform:
            sample = self.transform(sample)
            
        return sample, label

class ModelTrainingPipeline:
    """
    Complete training pipeline integrating feature extraction with hybrid model training.
    """
    
    def __init__(self, 
                 data_path: str = "data/processed/processed_reviews_professional.parquet",
                 feature_results_path: str = "data/processed/ultimate_feature_results.pkl",
                 use_pu_learning: bool = True,
                 pu_ratio: float = 0.2,
                 use_smote: bool = True,
                 test_size: float = 0.2,
                 val_size: float = 0.1,
                 random_state: int = 42):
        
        self.data_path = data_path
        self.feature_results_path = feature_results_path
        self.use_pu_learning = use_pu_learning
        self.pu_ratio = pu_ratio
        self.use_smote = use_smote
        self.test_size = test_size
        self.val_size = val_size
        self.random_state = random_state
        
        # Initialize components
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        
        # Data containers
        self.X_train = None
        self.X_val = None
        self.X_test = None
        self.y_train = None
        self.y_val = None
        self.y_test = None
        
        # Model components
        self.model = None
        self.trainer = None
        
        # Results storage
        self.results = {}
        
        logger.info("✅ Model training pipeline initialized")
    
    def load_data_and_features(self):
        """
        Load processed data and extract comprehensive features.
        """
        logger.info("📥 Loading data and features...")
        
        # Try to load pre-computed features first
        if Path(self.feature_results_path).exists():
            logger.info("📊 Loading pre-computed feature results...")
            with open(self.feature_results_path, 'rb') as f:
                feature_results = pickle.load(f)
            
            # Extract combined features
            X = feature_results['combined_features']
            
            # Load original data for labels
            try:
                df, metadata = load_ml_data(self.data_path)
                y = df['is_fake'].values
                
                logger.info(f"✅ Features loaded: {X.shape}")
                logger.info(f"✅ Labels loaded: {y.shape}")
                
                # Feature breakdown
                breakdown = feature_results['combined_metadata']['feature_breakdown']
                logger.info("🔍 Feature breakdown:")
                for feature_type, count in breakdown.items():
                    logger.info(f"   {feature_type}: {count} features")
                
                return X, y, df
                
            except Exception as e:
                logger.error(f"❌ Error loading original data: {e}")
                return None, None, None
        else:
            # Extract features using ultimate pipeline
            logger.info("🔄 Extracting features using ultimate pipeline...")
            try:
                # Load processed data
                df, metadata = load_ml_data(self.data_path)
                
                # Extract features
                pipeline = UltimateFeaturePipeline()
                feature_results = pipeline.extract_all_features(df)
                
                X = feature_results['combined_features']
                y = df['is_fake'].values
                
                logger.info(f"✅ Features extracted: {X.shape}")
                logger.info(f"✅ Labels extracted: {y.shape}")
                
                return X, y, df
                
            except Exception as e:
                logger.error(f"❌ Error extracting features: {e}")
                return None, None, None
    
    def prepare_data(self, X: np.ndarray, y: np.ndarray):
        """
        Prepare data for training: scaling, splitting, and handling imbalance.
        """
        logger.info("🔄 Preparing data for training...")
        
        # Check class distribution
        unique, counts = np.unique(y, return_counts=True)
        class_dist = dict(zip(unique, counts))
        logger.info(f"📊 Class distribution: {class_dist}")
        
        # Split data
        X_temp, self.X_test, y_temp, self.y_test = train_test_split(
            X, y, test_size=self.test_size, stratify=y, random_state=self.random_state
        )
        
        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            X_temp, y_temp, test_size=self.val_size/(1-self.test_size), 
            stratify=y_temp, random_state=self.random_state
        )
        
        logger.info(f"✅ Data split - Train: {self.X_train.shape[0]}, Val: {self.X_val.shape[0]}, Test: {self.X_test.shape[0]}")
        
        # Scale features
        self.X_train = self.scaler.fit_transform(self.X_train)
        self.X_val = self.scaler.transform(self.X_val)
        self.X_test = self.scaler.transform(self.X_test)
        
        # Handle class imbalance with SMOTE (only for training)
        if self.use_smote and not self.use_pu_learning:
            logger.info("🔄 Applying SMOTE for class balancing...")
            smote = SMOTE(random_state=self.random_state, k_neighbors=min(5, np.sum(self.y_train == 1) - 1))
            try:
                self.X_train, self.y_train = smote.fit_resample(self.X_train, self.y_train)
                
                unique_after, counts_after = np.unique(self.y_train, return_counts=True)
                class_dist_after = dict(zip(unique_after, counts_after))
                logger.info(f"📊 Class distribution after SMOTE: {class_dist_after}")
            except Exception as e:
                logger.warning(f"⚠️ SMOTE failed: {e}. Continuing without SMOTE.")
        
        # Prepare PU learning labels if needed
        if self.use_pu_learning:
            logger.info("🔄 Preparing PU learning labels...")
            self.y_train_pu = self._prepare_pu_labels(self.y_train)
            logger.info(f"📊 PU Labels - Positive: {np.sum(self.y_train_pu == 1)}, Unlabeled: {np.sum(self.y_train_pu == 0)}")
        
        logger.info("✅ Data preparation completed")
    
    def _prepare_pu_labels(self, y: np.ndarray) -> np.ndarray:
        """
        Convert binary labels to PU learning format.
        Keep some fake reviews as positive (1), mark others as unlabeled (0).
        """
        y_pu = y.copy()
        
        # Find fake reviews (label = 1)
        fake_indices = np.where(y == 1)[0]
        
        # Randomly select a subset to keep as labeled positive
        n_keep_labeled = int(len(fake_indices) * self.pu_ratio)
        keep_labeled = np.random.choice(fake_indices, size=n_keep_labeled, replace=False)
        
        # Mark rest as unlabeled (0)
        unlabel_indices = np.setdiff1d(fake_indices, keep_labeled)
        y_pu[unlabel_indices] = 0
        
        # All real reviews are also marked as unlabeled (0)
        real_indices = np.where(y == 0)[0]
        y_pu[real_indices] = 0
        
        return y_pu
    
    def create_data_loaders(self, batch_size: int = 32):
        """
        Create PyTorch data loaders.
        """
        logger.info("🔄 Creating data loaders...")
        
        # Use PU labels for training if enabled
        y_train_use = self.y_train_pu if self.use_pu_learning else self.y_train
        
        # Create datasets
        train_dataset = ReviewDataset(self.X_train, y_train_use)
        val_dataset = ReviewDataset(self.X_val, self.y_val)
        test_dataset = ReviewDataset(self.X_test, self.y_test)
        
        # Create data loaders
        train_loader = data.DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True, num_workers=0
        )
        val_loader = data.DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False, num_workers=0
        )
        test_loader = data.DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False, num_workers=0
        )
        
        logger.info(f"✅ Data loaders created - Batch size: {batch_size}")
        
        return train_loader, val_loader, test_loader
    
    def initialize_model(self, model_config: Dict[str, Any] = None):
        """
        Initialize the hybrid CNN-BiLSTM model.
        """
        logger.info("🔄 Initializing hybrid model...")
        
        if model_config is None:
            model_config = {
                'input_dim': self.X_train.shape[1],  # Should be 1222
                'cnn_filters': 128,
                'cnn_kernel_sizes': [3, 4, 5],
                'lstm_hidden_dim': 256,
                'lstm_num_layers': 2,
                'attention_dim': 128,
                'dropout_rate': 0.3,
                'num_classes': 2
            }
        
        # Initialize model
        self.model = HybridCNNBiLSTM(**model_config)
        
        # Initialize trainer
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.trainer = HybridModelTrainer(
            model=self.model,
            device=device,
            use_pu_learning=self.use_pu_learning,
            pu_prior=self.pu_ratio
        )
        
        logger.info(f"✅ Model initialized with {sum(p.numel() for p in self.model.parameters()):,} parameters")
        
        return model_config
    
    def train_model(self, train_loader, val_loader, epochs: int = 50, early_stop_patience: int = 10):
        """
        Train the hybrid model.
        """
        logger.info("🚀 Starting model training...")
        
        # Train the model
        history = self.trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=epochs,
            early_stop_patience=early_stop_patience
        )
        
        logger.info("✅ Model training completed!")
        
        return history
    
    def evaluate_model(self, test_loader):
        """
        Evaluate the trained model with comprehensive metrics.
        """
        logger.info("📊 Evaluating model performance...")
        
        # Detailed evaluation
        results = self.trainer.evaluate_detailed(test_loader)
        
        # Print results
        self._print_evaluation_results(results)
        
        # Store results
        self.results['test_evaluation'] = results
        
        return results
    
    def _print_evaluation_results(self, results: Dict[str, Any]):
        """
        Print comprehensive evaluation results.
        """
        print("\n" + "="*60)
        print("📊 MODEL EVALUATION RESULTS")
        print("="*60)
        
        # Overall metrics
        print(f"🎯 Overall Performance:")
        print(f"   Weighted F1: {results['f1_weighted']:.4f}")
        print(f"   Weighted Precision: {results['precision_weighted']:.4f}")
        print(f"   Weighted Recall: {results['recall_weighted']:.4f}")
        print(f"   AUC-ROC: {results['auc']:.4f}")
        
        # Per-class metrics
        print(f"\n📋 Per-Class Performance:")
        classes = ['Real', 'Fake']
        for i, class_name in enumerate(classes):
            if i < len(results['precision']):
                print(f"   {class_name} Reviews:")
                print(f"      Precision: {results['precision'][i]:.4f}")
                print(f"      Recall: {results['recall'][i]:.4f}")
                print(f"      F1-Score: {results['f1'][i]:.4f}")
                print(f"      Support: {results['support'][i]}")
        
        # Confusion Matrix
        print(f"\n🔍 Confusion Matrix:")
        cm = results['confusion_matrix']
        print(f"              Predicted")
        print(f"              Real  Fake")
        print(f"   Actual Real {cm[0,0]:4d}  {cm[0,1]:4d}")
        print(f"        Fake {cm[1,0]:4d}  {cm[1,1]:4d}")
        
        # Additional insights
        total_samples = cm.sum()
        correct_predictions = cm[0,0] + cm[1,1]
        accuracy = correct_predictions / total_samples
        print(f"\n📈 Additional Metrics:")
        print(f"   Accuracy: {accuracy:.4f}")
        print(f"   Total Samples: {total_samples}")
        print(f"   Correct Predictions: {correct_predictions}")
    
    def plot_results(self, save_path: str = None):
        """
        Plot comprehensive results including training history and evaluation metrics.
        """
        fig = plt.figure(figsize=(20, 15))
        
        # Training history (if available)
        if hasattr(self.trainer, 'history') and self.trainer.history:
            # Loss plot
            plt.subplot(3, 3, 1)
            plt.plot(self.trainer.history['train_loss'], label='Train Loss', marker='o')
            plt.plot(self.trainer.history['val_loss'], label='Val Loss', marker='s')
            plt.title('Training and Validation Loss')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.legend()
            plt.grid(True)
            
            # F1 Score plot
            plt.subplot(3, 3, 2)
            plt.plot(self.trainer.history['train_f1'], label='Train F1', marker='o')
            plt.plot(self.trainer.history['val_f1'], label='Val F1', marker='s')
            plt.title('F1 Score Progress')
            plt.xlabel('Epoch')
            plt.ylabel('F1 Score')
            plt.legend()
            plt.grid(True)
            
            # AUC plot
            plt.subplot(3, 3, 3)
            plt.plot(self.trainer.history['train_auc'], label='Train AUC', marker='o')
            plt.plot(self.trainer.history['val_auc'], label='Val AUC', marker='s')
            plt.title('AUC Score Progress')
            plt.xlabel('Epoch')
            plt.ylabel('AUC')
            plt.legend()
            plt.grid(True)
        
        # Test evaluation results
        if 'test_evaluation' in self.results:
            results = self.results['test_evaluation']
            
            # Confusion Matrix
            plt.subplot(3, 3, 4)
            cm = results['confusion_matrix']
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'])
            plt.title('Confusion Matrix')
            plt.ylabel('Actual')
            plt.xlabel('Predicted')
            
            # Precision, Recall, F1 bar plot
            plt.subplot(3, 3, 5)
            classes = ['Real', 'Fake']
            x = np.arange(len(classes))
            width = 0.25
            
            plt.bar(x - width, results['precision'], width, label='Precision')
            plt.bar(x, results['recall'], width, label='Recall')
            plt.bar(x + width, results['f1'], width, label='F1-Score')
            
            plt.xlabel('Class')
            plt.ylabel('Score')
            plt.title('Per-Class Performance')
            plt.xticks(x, classes)
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            # ROC Curve (if available)
            try:
                from sklearn.metrics import roc_curve
                fpr, tpr, _ = roc_curve(results['true_labels'], results['probabilities'][:, 1])
                
                plt.subplot(3, 3, 6)
                plt.plot(fpr, tpr, color='darkorange', lw=2, 
                        label=f'ROC Curve (AUC = {results["auc"]:.4f})')
                plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', alpha=0.5)
                plt.xlim([0.0, 1.0])
                plt.ylim([0.0, 1.05])
                plt.xlabel('False Positive Rate')
                plt.ylabel('True Positive Rate')
                plt.title('ROC Curve')
                plt.legend(loc="lower right")
                plt.grid(True, alpha=0.3)
            except:
                pass
            
            # Prediction distribution
            plt.subplot(3, 3, 7)
            fake_probs = results['probabilities'][results['true_labels'] == 1, 1]
            real_probs = results['probabilities'][results['true_labels'] == 0, 1]
            
            plt.hist(real_probs, bins=30, alpha=0.7, label='Real Reviews', density=True)
            plt.hist(fake_probs, bins=30, alpha=0.7, label='Fake Reviews', density=True)
            plt.xlabel('Fake Probability')
            plt.ylabel('Density')
            plt.title('Prediction Probability Distribution')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            # Feature importance (if available)
            if hasattr(self.model, 'feature_importance') and self.model.feature_importance is not None:
                plt.subplot(3, 3, 8)
                importance = self.model.feature_importance.mean(axis=0)  # Average across sequence
                top_features = np.argsort(importance)[-20:]  # Top 20 features
                
                plt.barh(range(len(top_features)), importance[top_features])
                plt.xlabel('Attention Weight')
                plt.ylabel('Feature Index')
                plt.title('Top 20 Feature Importance (Attention Weights)')
                plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"✅ Results plots saved to {save_path}")
        
        plt.show()
    
    def save_model_and_results(self, model_path: str = "models/hybrid_cnn_bilstm_model.pth",
                              results_path: str = "results/training_results.pkl"):
        """
        Save the trained model and results.
        """
        logger.info("💾 Saving model and results...")
        
        # Create directories
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        Path(results_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Save model
        self.trainer.save_model(model_path)
        
        # Save complete results
        complete_results = {
            'training_history': self.trainer.history if hasattr(self.trainer, 'history') else None,
            'test_evaluation': self.results.get('test_evaluation', None),
            'model_config': {
                'input_dim': self.model.input_dim,
                'lstm_hidden_dim': self.model.lstm_hidden_dim,
                'num_classes': self.model.num_classes
            },
            'training_config': {
                'use_pu_learning': self.use_pu_learning,
                'pu_ratio': self.pu_ratio,
                'use_smote': self.use_smote,
                'test_size': self.test_size,
                'val_size': self.val_size
            },
            'data_info': {
                'train_samples': self.X_train.shape[0] if self.X_train is not None else 0,
                'val_samples': self.X_val.shape[0] if self.X_val is not None else 0,
                'test_samples': self.X_test.shape[0] if self.X_test is not None else 0,
                'feature_dimensions': self.X_train.shape[1] if self.X_train is not None else 0
            }
        }
        
        with open(results_path, 'wb') as f:
            pickle.dump(complete_results, f)
        
        logger.info(f"✅ Model saved to: {model_path}")
        logger.info(f"✅ Results saved to: {results_path}")
    
    def run_complete_pipeline(self, 
                            batch_size: int = 32,
                            epochs: int = 50,
                            early_stop_patience: int = 10,
                            model_config: Dict[str, Any] = None):
        """
        Run the complete training pipeline from data loading to evaluation.
        """
        logger.info("🚀 STARTING COMPLETE TRAINING PIPELINE")
        logger.info("=" * 60)
        
        try:
            # Step 1: Load data and features
            X, y, df = self.load_data_and_features()
            if X is None:
                logger.error("❌ Failed to load data and features")
                return None
            
            # Step 2: Prepare data
            self.prepare_data(X, y)
            
            # Step 3: Create data loaders
            train_loader, val_loader, test_loader = self.create_data_loaders(batch_size)
            
            # Step 4: Initialize model
            model_config = self.initialize_model(model_config)
            
            # Step 5: Train model
            history = self.train_model(train_loader, val_loader, epochs, early_stop_patience)
            
            # Step 6: Evaluate model
            results = self.evaluate_model(test_loader)
            
            # Step 7: Plot results
            self.plot_results(save_path="results/training_results.png")
            
            # Step 8: Save model and results
            self.save_model_and_results()
            
            logger.info("🎉 TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
            
            return {
                'model': self.model,
                'trainer': self.trainer,
                'results': results,
                'history': history
            }
            
        except Exception as e:
            logger.error(f"❌ Pipeline failed: {e}")
            import traceback
            traceback.print_exc()
            return None

def main():
    """Main function for running the training pipeline."""
    
    print("🚀 Persian Fake Review Detection - Hybrid CNN-BiLSTM Training Pipeline")
    print("=" * 80)
    
    # Initialize pipeline
    pipeline = ModelTrainingPipeline(
        use_pu_learning=True,     # Use PU learning for semi-supervised training
        pu_ratio=0.3,             # Use 30% of fake reviews as labeled
        use_smote=False,          # Don't use SMOTE with PU learning
        test_size=0.2,            # 20% for testing
        val_size=0.15             # 15% for validation
    )
    
    # Model configuration
    model_config = {
        'input_dim': 1222,        # Our comprehensive feature space
        'cnn_filters': 128,
        'cnn_kernel_sizes': [3, 4, 5],
        'lstm_hidden_dim': 256,
        'lstm_num_layers': 2,
        'attention_dim': 128,
        'dropout_rate': 0.3,
        'num_classes': 2
    }
    
    # Run complete pipeline
    results = pipeline.run_complete_pipeline(
        batch_size=16,            # Smaller batch size for stability
        epochs=30,                # Moderate number of epochs
        early_stop_patience=8,    # Early stopping patience
        model_config=model_config
    )
    
    if results:
        print("\n🎉 Training completed successfully!")
        print("📊 Check the results/ directory for plots and saved models")
    else:
        print("\n❌ Training failed - check logs for details")

if __name__ == "__main__":
    main()
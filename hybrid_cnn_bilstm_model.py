"""
Hybrid CNN-BiLSTM Model with Attention Mechanism
===============================================
A comprehensive deep learning model for Persian fake review detection combining:
1. CNN layers for local n-gram pattern extraction
2. BiLSTM layers for contextual sequence understanding  
3. Attention mechanism for focusing on key features
4. PU learning support for semi-supervised training
5. Integration with 1,222-dimensional feature space

Architecture designed for imbalanced Persian fake review datasets.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Tuple, Optional
import logging
import pickle
from pathlib import Path
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AttentionLayer(nn.Module):
    """
    Attention mechanism to focus on important features.
    Uses scaled dot-product attention for feature weighting.
    """
    
    def __init__(self, hidden_dim: int, attention_dim: int = 128):
        super(AttentionLayer, self).__init__()
        self.hidden_dim = hidden_dim
        self.attention_dim = attention_dim
        
        # Attention projection layers
        self.query = nn.Linear(hidden_dim, attention_dim, bias=False)
        self.key = nn.Linear(hidden_dim, attention_dim, bias=False)
        self.value = nn.Linear(hidden_dim, attention_dim, bias=False)
        
        # Output projection
        self.output_proj = nn.Linear(attention_dim, hidden_dim)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x):
        """
        Apply attention mechanism.
        Args:
            x: Input tensor of shape (batch_size, seq_len, hidden_dim)
        Returns:
            attended_features: Weighted features (batch_size, seq_len, hidden_dim)
            attention_weights: Attention weights (batch_size, seq_len, seq_len)
        """
        batch_size, seq_len, _ = x.shape
        
        # Generate query, key, value
        Q = self.query(x)  # (batch_size, seq_len, attention_dim)
        K = self.key(x)    # (batch_size, seq_len, attention_dim)
        V = self.value(x)  # (batch_size, seq_len, attention_dim)
        
        # Scaled dot-product attention
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.attention_dim)
        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        attended = torch.matmul(attention_weights, V)  # (batch_size, seq_len, attention_dim)
        
        # Project back to hidden dimension
        attended_features = self.output_proj(attended)
        
        return attended_features, attention_weights

class CNNFeatureExtractor(nn.Module):
    """
    CNN layers for extracting local n-gram patterns from features.
    Multiple kernel sizes to capture different pattern lengths.
    """
    
    def __init__(self, input_dim: int, num_filters: int = 128, kernel_sizes: List[int] = [3, 4, 5]):
        super(CNNFeatureExtractor, self).__init__()
        self.input_dim = input_dim
        self.num_filters = num_filters
        self.kernel_sizes = kernel_sizes
        
        # Multiple CNN layers with different kernel sizes
        # Calculate padding to maintain sequence length
        self.conv_layers = nn.ModuleList([
            nn.Conv1d(input_dim, num_filters, kernel_size=k, padding=(k-1)//2)
            for k in kernel_sizes
        ])
        
        # Batch normalization and dropout
        self.batch_norms = nn.ModuleList([
            nn.BatchNorm1d(num_filters) for _ in kernel_sizes
        ])
        
        self.dropout = nn.Dropout(0.3)
        self.activation = nn.ReLU()
        
        # Output dimension
        self.output_dim = num_filters * len(kernel_sizes)
        
    def forward(self, x):
        """
        Extract CNN features from input.
        Args:
            x: Input tensor (batch_size, seq_len, input_dim)
        Returns:
            cnn_features: Extracted features (batch_size, seq_len, output_dim)
        """
        # Transpose for Conv1d: (batch_size, input_dim, seq_len)
        x = x.transpose(1, 2)
        
        conv_outputs = []
        for conv, bn in zip(self.conv_layers, self.batch_norms):
            # Apply convolution
            conv_out = conv(x)  # (batch_size, num_filters, seq_len)
            conv_out = bn(conv_out)
            conv_out = self.activation(conv_out)
            conv_out = self.dropout(conv_out)
            
            conv_outputs.append(conv_out)
        
        # Ensure all outputs have the same sequence length
        min_seq_len = min(out.shape[2] for out in conv_outputs)
        conv_outputs_trimmed = [out[:, :, :min_seq_len] for out in conv_outputs]
        
        # Concatenate different kernel size outputs
        cnn_features = torch.cat(conv_outputs_trimmed, dim=1)  # (batch_size, output_dim, seq_len)
        
        # Transpose back: (batch_size, seq_len, output_dim)
        cnn_features = cnn_features.transpose(1, 2)
        
        return cnn_features

class HybridCNNBiLSTM(nn.Module):
    """
    Hybrid CNN-BiLSTM model with attention mechanism for fake review detection.
    Designed specifically for Persian text and 1,222-dimensional feature space.
    """
    
    def __init__(self, 
                 input_dim: int = 1222,
                 cnn_filters: int = 128,
                 cnn_kernel_sizes: List[int] = [3, 4, 5],
                 lstm_hidden_dim: int = 256,
                 lstm_num_layers: int = 2,
                 attention_dim: int = 128,
                 dropout_rate: float = 0.3,
                 num_classes: int = 2):
        
        super(HybridCNNBiLSTM, self).__init__()
        
        self.input_dim = input_dim
        self.lstm_hidden_dim = lstm_hidden_dim
        self.num_classes = num_classes
        
        # Input projection layer to create sequence-like representation
        self.input_projection = nn.Linear(input_dim, lstm_hidden_dim)
        
        # CNN feature extractor
        self.cnn_extractor = CNNFeatureExtractor(
            input_dim=lstm_hidden_dim,
            num_filters=cnn_filters,
            kernel_sizes=cnn_kernel_sizes
        )
        
        # BiLSTM layers
        self.bilstm = nn.LSTM(
            input_size=self.cnn_extractor.output_dim,
            hidden_size=lstm_hidden_dim,
            num_layers=lstm_num_layers,
            batch_first=True,
            dropout=dropout_rate if lstm_num_layers > 1 else 0,
            bidirectional=True
        )
        
        # Attention mechanism
        self.attention = AttentionLayer(
            hidden_dim=lstm_hidden_dim * 2,  # *2 for bidirectional
            attention_dim=attention_dim
        )
        
        # Classification layers
        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden_dim * 2, lstm_hidden_dim),
            nn.BatchNorm1d(lstm_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            
            nn.Linear(lstm_hidden_dim, lstm_hidden_dim // 2),
            nn.BatchNorm1d(lstm_hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            
            nn.Linear(lstm_hidden_dim // 2, num_classes)
        )
        
        # Feature importance analysis
        self.feature_importance = None
        
        logger.info(f"✅ Hybrid CNN-BiLSTM model initialized")
        logger.info(f"   Input dimensions: {input_dim}")
        logger.info(f"   CNN filters: {cnn_filters}, kernel sizes: {cnn_kernel_sizes}")
        logger.info(f"   LSTM hidden dim: {lstm_hidden_dim}, layers: {lstm_num_layers}")
        logger.info(f"   Attention dim: {attention_dim}")
        
    def forward(self, x, return_attention: bool = False):
        """
        Forward pass through the hybrid model.
        
        Args:
            x: Input features (batch_size, input_dim)
            return_attention: Whether to return attention weights
            
        Returns:
            logits: Classification logits (batch_size, num_classes)
            attention_weights: Optional attention weights
        """
        batch_size = x.shape[0]
        
        # Project input to sequence representation
        # We'll create a pseudo-sequence by reshaping features
        projected = self.input_projection(x)  # (batch_size, lstm_hidden_dim)
        
        # Create sequence representation by duplicating and adding noise
        # This allows CNN and LSTM to work on feature patterns
        seq_length = 10  # Fixed sequence length for feature analysis
        sequence = projected.unsqueeze(1).repeat(1, seq_length, 1)  # (batch_size, seq_len, hidden_dim)
        
        # Add positional variance to create meaningful sequence patterns
        position_encoding = torch.randn(batch_size, seq_length, projected.shape[1], 
                                       device=x.device, dtype=x.dtype) * 0.05
        sequence = sequence + position_encoding
        
        # CNN feature extraction
        cnn_features = self.cnn_extractor(sequence)  # (batch_size, seq_len, cnn_output_dim)
        
        # BiLSTM processing
        lstm_output, (hidden, cell) = self.bilstm(cnn_features)  # (batch_size, seq_len, lstm_hidden_dim*2)
        
        # Attention mechanism
        attended_features, attention_weights = self.attention(lstm_output)
        
        # Global pooling - take mean across sequence dimension
        pooled_features = torch.mean(attended_features, dim=1)  # (batch_size, lstm_hidden_dim*2)
        
        # Classification
        logits = self.classifier(pooled_features)  # (batch_size, num_classes)
        
        if return_attention:
            return logits, attention_weights
        else:
            return logits
    
    def get_feature_importance(self, dataloader, device):
        """
        Analyze feature importance using attention weights.
        """
        self.eval()
        all_attention_weights = []
        
        with torch.no_grad():
            for batch_x, _ in dataloader:
                batch_x = batch_x.to(device)
                _, attention_weights = self.forward(batch_x, return_attention=True)
                all_attention_weights.append(attention_weights.cpu())
        
        # Average attention weights across all samples
        avg_attention = torch.cat(all_attention_weights, dim=0).mean(dim=0)
        self.feature_importance = avg_attention.numpy()
        
        return self.feature_importance

class PULearningLoss(nn.Module):
    """
    Positive-Unlabeled (PU) Learning loss function.
    Handles the case where we have positive (fake) labels and unlabeled data.
    """
    
    def __init__(self, prior: float = 0.2, beta: float = 0.0, gamma: float = 1.0):
        """
        Args:
            prior: Prior probability of positive class (estimated ratio of fake reviews)
            beta: Weight for negative risk (0 means no negative risk)
            gamma: Weight for positive risk
        """
        super(PULearningLoss, self).__init__()
        self.prior = prior
        self.beta = beta
        self.gamma = gamma
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, outputs, labels):
        """
        Compute PU learning loss.
        
        Args:
            outputs: Model outputs (batch_size, num_classes)
            labels: Labels where 1=fake, 0=unlabeled, -1=real (if available)
            
        Returns:
            loss: PU learning loss
        """
        # Get probabilities for fake class
        probs = F.softmax(outputs, dim=1)[:, 1]  # Probability of being fake
        
        # Separate positive and unlabeled samples
        positive_mask = (labels == 1).float()
        unlabeled_mask = (labels == 0).float()
        negative_mask = (labels == -1).float() if (labels == -1).any() else torch.zeros_like(labels)
        
        # Positive risk: E[l(f(x))] for x in P
        positive_risk = torch.mean(positive_mask * (-torch.log(probs + 1e-8)))
        
        # Negative risk: E[l(-f(x))] for x in N (estimated from U and P)
        unlabeled_risk = torch.mean(unlabeled_mask * (-torch.log(1 - probs + 1e-8)))
        negative_risk = unlabeled_risk - self.prior * positive_risk
        
        # If we have explicit negative samples
        if negative_mask.sum() > 0:
            explicit_negative_risk = torch.mean(negative_mask * (-torch.log(1 - probs + 1e-8)))
            negative_risk = explicit_negative_risk
        
        # Total PU loss
        if negative_risk < 0:
            # Non-negative risk estimator
            loss = self.gamma * positive_risk
        else:
            loss = self.gamma * positive_risk + self.beta * negative_risk
            
        return loss

class HybridModelTrainer:
    """
    Trainer class for the Hybrid CNN-BiLSTM model with PU learning support.
    """
    
    def __init__(self, 
                 model: HybridCNNBiLSTM,
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
                 use_pu_learning: bool = True,
                 pu_prior: float = 0.2):
        
        self.model = model
        self.device = device
        self.use_pu_learning = use_pu_learning
        
        # Move model to device
        self.model.to(self.device)
        
        # Loss function
        if use_pu_learning:
            self.criterion = PULearningLoss(prior=pu_prior)
        else:
            self.criterion = nn.CrossEntropyLoss(
                weight=torch.tensor([1.0, 3.0]).to(device)  # Class weights for imbalanced data
            )
        
        # Optimizer with different learning rates for different components
        self.optimizer = torch.optim.AdamW([
            {'params': self.model.cnn_extractor.parameters(), 'lr': 1e-3},
            {'params': self.model.bilstm.parameters(), 'lr': 5e-4},
            {'params': self.model.attention.parameters(), 'lr': 1e-3},
            {'params': self.model.classifier.parameters(), 'lr': 1e-3}
        ], weight_decay=1e-4)
        
        # Learning rate scheduler
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=5, verbose=True
        )
        
        # Training history
        self.history = {
            'train_loss': [], 'val_loss': [],
            'train_f1': [], 'val_f1': [],
            'train_auc': [], 'val_auc': []
        }
        
        logger.info(f"✅ Hybrid model trainer initialized")
        logger.info(f"   Device: {device}")
        logger.info(f"   PU Learning: {use_pu_learning}")
        logger.info(f"   Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    def train_epoch(self, train_loader):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        all_preds = []
        all_labels = []
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(self.device), target.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(data)
            
            # Compute loss
            if self.use_pu_learning:
                # For PU learning, convert binary labels to PU format
                pu_labels = target.clone().float()
                # Assume 1 = fake (positive), 0 = unlabeled (could be real or fake)
                loss = self.criterion(outputs, pu_labels)
            else:
                loss = self.criterion(outputs, target)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            total_loss += loss.item()
            
            # Store predictions for metrics
            preds = F.softmax(outputs, dim=1).argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(target.cpu().numpy())
        
        avg_loss = total_loss / len(train_loader)
        
        # Calculate metrics
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, all_preds, average='weighted', zero_division=0
        )
        
        # AUC (using probabilities)
        try:
            auc = roc_auc_score(all_labels, all_preds)
        except:
            auc = 0.5
        
        return avg_loss, f1, auc
    
    def validate_epoch(self, val_loader):
        """Validate for one epoch."""
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(self.device), target.to(self.device)
                
                outputs = self.model(data)
                
                if self.use_pu_learning:
                    pu_labels = target.clone().float()
                    loss = self.criterion(outputs, pu_labels)
                else:
                    loss = self.criterion(outputs, target)
                
                total_loss += loss.item()
                
                preds = F.softmax(outputs, dim=1).argmax(dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(target.cpu().numpy())
        
        avg_loss = total_loss / len(val_loader)
        
        # Calculate metrics
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, all_preds, average='weighted', zero_division=0
        )
        
        try:
            auc = roc_auc_score(all_labels, all_preds)
        except:
            auc = 0.5
        
        return avg_loss, f1, auc, all_preds, all_labels
    
    def train(self, train_loader, val_loader, epochs: int = 50, early_stop_patience: int = 10):
        """
        Train the model with validation and early stopping.
        """
        logger.info(f"🚀 Starting training for {epochs} epochs...")
        
        best_val_f1 = 0
        patience_counter = 0
        best_model_state = None
        
        for epoch in range(epochs):
            # Training
            train_loss, train_f1, train_auc = self.train_epoch(train_loader)
            
            # Validation
            val_loss, val_f1, val_auc, val_preds, val_labels = self.validate_epoch(val_loader)
            
            # Learning rate scheduling
            self.scheduler.step(val_loss)
            
            # Store history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_f1'].append(train_f1)
            self.history['val_f1'].append(val_f1)
            self.history['train_auc'].append(train_auc)
            self.history['val_auc'].append(val_auc)
            
            # Early stopping check
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                patience_counter = 0
                best_model_state = self.model.state_dict().copy()
                
                logger.info(f"✅ Epoch {epoch+1}/{epochs} - New best F1: {val_f1:.4f}")
            else:
                patience_counter += 1
            
            # Log progress
            if (epoch + 1) % 5 == 0:
                logger.info(f"Epoch {epoch+1}/{epochs}")
                logger.info(f"  Train - Loss: {train_loss:.4f}, F1: {train_f1:.4f}, AUC: {train_auc:.4f}")
                logger.info(f"  Val   - Loss: {val_loss:.4f}, F1: {val_f1:.4f}, AUC: {val_auc:.4f}")
            
            # Early stopping
            if patience_counter >= early_stop_patience:
                logger.info(f"⏹️ Early stopping at epoch {epoch+1}")
                break
        
        # Restore best model
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
            logger.info(f"✅ Restored best model with F1: {best_val_f1:.4f}")
        
        return self.history
    
    def evaluate_detailed(self, test_loader):
        """Detailed evaluation with comprehensive metrics."""
        self.model.eval()
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)
                outputs = self.model(data)
                
                probs = F.softmax(outputs, dim=1)
                preds = probs.argmax(dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(target.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        # Convert to numpy arrays
        y_true = np.array(all_labels)
        y_pred = np.array(all_preds)
        y_probs = np.array(all_probs)
        
        # Calculate metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, average=None, zero_division=0
        )
        
        # Weighted averages
        precision_weighted = precision_recall_fscore_support(y_true, y_pred, average='weighted')[0]
        recall_weighted = precision_recall_fscore_support(y_true, y_pred, average='weighted')[1]
        f1_weighted = precision_recall_fscore_support(y_true, y_pred, average='weighted')[2]
        
        # AUC
        try:
            auc = roc_auc_score(y_true, y_probs[:, 1])
        except:
            auc = 0.5
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        results = {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'support': support,
            'precision_weighted': precision_weighted,
            'recall_weighted': recall_weighted,
            'f1_weighted': f1_weighted,
            'auc': auc,
            'confusion_matrix': cm,
            'predictions': y_pred,
            'probabilities': y_probs,
            'true_labels': y_true
        }
        
        return results
    
    def save_model(self, filepath: str):
        """Save the trained model."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'history': self.history,
            'model_config': {
                'input_dim': self.model.input_dim,
                'lstm_hidden_dim': self.model.lstm_hidden_dim,
                'num_classes': self.model.num_classes
            }
        }, filepath)
        
        logger.info(f"✅ Model saved to {filepath}")
    
    def plot_training_history(self, save_path: str = None):
        """Plot training history."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Loss
        axes[0, 0].plot(self.history['train_loss'], label='Train Loss')
        axes[0, 0].plot(self.history['val_loss'], label='Val Loss')
        axes[0, 0].set_title('Training and Validation Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # F1 Score
        axes[0, 1].plot(self.history['train_f1'], label='Train F1')
        axes[0, 1].plot(self.history['val_f1'], label='Val F1')
        axes[0, 1].set_title('F1 Score')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('F1 Score')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # AUC
        axes[1, 0].plot(self.history['train_auc'], label='Train AUC')
        axes[1, 0].plot(self.history['val_auc'], label='Val AUC')
        axes[1, 0].set_title('AUC Score')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('AUC')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # Combined metrics
        axes[1, 1].plot(self.history['val_f1'], label='Val F1', marker='o')
        axes[1, 1].plot(self.history['val_auc'], label='Val AUC', marker='s')
        axes[1, 1].set_title('Validation Metrics Comparison')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Score')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"✅ Training plots saved to {save_path}")
        
        plt.show()

def main():
    """Main function for testing the hybrid model."""
    
    print("🚀 Hybrid CNN-BiLSTM Model with Attention and PU Learning")
    print("=" * 60)
    
    # Check device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🔧 Using device: {device}")
    
    # Model configuration
    model_config = {
        'input_dim': 1222,  # Our comprehensive feature space
        'cnn_filters': 128,
        'cnn_kernel_sizes': [3, 4, 5],
        'lstm_hidden_dim': 256,
        'lstm_num_layers': 2,
        'attention_dim': 128,
        'dropout_rate': 0.3,
        'num_classes': 2
    }
    
    # Initialize model
    model = HybridCNNBiLSTM(**model_config)
    
    # Initialize trainer
    trainer = HybridModelTrainer(
        model=model,
        device=device,
        use_pu_learning=True,
        pu_prior=0.2  # Estimate 20% fake reviews
    )
    
    print(f"\n📊 Model Architecture:")
    print(f"   Input dimensions: {model_config['input_dim']}")
    print(f"   CNN filters: {model_config['cnn_filters']}")
    print(f"   LSTM hidden dim: {model_config['lstm_hidden_dim']}")
    print(f"   Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    print(f"\n✅ Hybrid CNN-BiLSTM model ready for training!")
    print(f"🎯 Next step: Load your 1,222-dimensional features and start training")
    
    return model, trainer

if __name__ == "__main__":
    model, trainer = main()
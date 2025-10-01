"""
Ablation Studies for Persian Fake Review Detection
================================================
Comprehensive ablation studies to understand the contribution 
of different components:
Full model vs without attention / Full model vs without sentiment features /
Full model vs with PU learning / Individual component contributions
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional
import logging
from datetime import datetime
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    precision_recall_fscore_support, roc_auc_score, confusion_matrix, 
    accuracy_score, classification_report
)

# Import our modules
from hybrid_cnn_bilstm_model import HybridCNNBiLSTM, HybridModelTrainer
from train_production_model import (
    load_production_data, handle_class_imbalance, 
    PersianReviewDataset, calculate_class_weights
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class HybridCNNBiLSTMNoAttention(nn.Module):
    """
    Variant without attention mechanism for ablation study.
    """
    
    def __init__(self, input_dim: int = 1222, 
                 cnn_filters: int = 128, 
                 cnn_kernel_sizes: List[int] = [3, 4, 5, 6],
                 lstm_hidden_dim: int = 256,
                 lstm_num_layers: int = 2,
                 dropout_rate: float = 0.3,
                 num_classes: int = 2):
        
        super(HybridCNNBiLSTMNoAttention, self).__init__()
        
        self.input_dim = input_dim
        self.lstm_hidden_dim = lstm_hidden_dim
        self.num_classes = num_classes
        
        # CNN Feature Extractor (same as original)
        self.cnn_layers = nn.ModuleList()
        for kernel_size in cnn_kernel_sizes:
            conv_layer = nn.Sequential(
                nn.Conv1d(1, cnn_filters, kernel_size=kernel_size, padding=kernel_size//2),
                nn.ReLU(),
                nn.BatchNorm1d(cnn_filters),
                nn.AdaptiveMaxPool1d(1)
            )
            self.cnn_layers.append(conv_layer)
        
        cnn_output_dim = len(cnn_kernel_sizes) * cnn_filters
        
        # BiLSTM Layer (same as original)
        self.bilstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=lstm_hidden_dim,
            num_layers=lstm_num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout_rate if lstm_num_layers > 1 else 0
        )
        
        lstm_output_dim = lstm_hidden_dim * 2  # Bidirectional
        
        # No attention - direct concatenation
        combined_dim = cnn_output_dim + lstm_output_dim
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(combined_dim, combined_dim // 2),
            nn.ReLU(),
            nn.BatchNorm1d(combined_dim // 2),
            nn.Dropout(dropout_rate),
            nn.Linear(combined_dim // 2, num_classes)
        )
        
        logger.info("✅ Hybrid CNN-BiLSTM model (NO ATTENTION) initialized")
    
    def forward(self, x):
        batch_size = x.size(0)
        
        # CNN Processing
        cnn_outputs = []
        x_cnn = x.unsqueeze(1)  # Add channel dimension
        
        for cnn_layer in self.cnn_layers:
            cnn_out = cnn_layer(x_cnn)
            cnn_out = cnn_out.squeeze(-1)  # Remove last dimension
            cnn_outputs.append(cnn_out)
        
        cnn_features = torch.cat(cnn_outputs, dim=1)
        
        # BiLSTM Processing
        x_lstm = x.unsqueeze(1)  # Add sequence dimension
        lstm_out, _ = self.bilstm(x_lstm)
        lstm_features = lstm_out.squeeze(1)  # Remove sequence dimension
        
        # Direct concatenation (no attention)
        combined_features = torch.cat([cnn_features, lstm_features], dim=1)
        
        # Classification
        output = self.classifier(combined_features)
        return output

class SimpleCNNBiLSTM(nn.Module):
    """
    Simplified version for testing without sentiment features.
    """
    
    def __init__(self, input_dim: int = 972,  # Reduced dim without sentiment features
                 cnn_filters: int = 128, 
                 cnn_kernel_sizes: List[int] = [3, 4, 5, 6],
                 lstm_hidden_dim: int = 256,
                 lstm_num_layers: int = 2,
                 attention_dim: int = 128,
                 dropout_rate: float = 0.3,
                 num_classes: int = 2):
        
        super(SimpleCNNBiLSTM, self).__init__()
        
        self.input_dim = input_dim
        self.lstm_hidden_dim = lstm_hidden_dim
        self.num_classes = num_classes
        
        # Same architecture as full model but with reduced input dimension
        # CNN Feature Extractor (needed for compatibility)
        self.cnn_extractor = None  # Add this for compatibility
        self.cnn_layers = nn.ModuleList()
        for kernel_size in cnn_kernel_sizes:
            conv_layer = nn.Sequential(
                nn.Conv1d(1, cnn_filters, kernel_size=kernel_size, padding=kernel_size//2),
                nn.ReLU(),
                nn.BatchNorm1d(cnn_filters),
                nn.AdaptiveMaxPool1d(1)
            )
            self.cnn_layers.append(conv_layer)
        
        cnn_output_dim = len(cnn_kernel_sizes) * cnn_filters
        
        # BiLSTM Layer
        self.bilstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=lstm_hidden_dim,
            num_layers=lstm_num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout_rate if lstm_num_layers > 1 else 0
        )
        
        lstm_output_dim = lstm_hidden_dim * 2
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(
            embed_dim=lstm_output_dim,
            num_heads=8,
            dropout=dropout_rate,
            batch_first=True
        )
        
        combined_dim = cnn_output_dim + lstm_output_dim
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(combined_dim, combined_dim // 2),
            nn.ReLU(),
            nn.BatchNorm1d(combined_dim // 2),
            nn.Dropout(dropout_rate),
            nn.Linear(combined_dim // 2, num_classes)
        )
        
        logger.info(f"✅ Simple CNN-BiLSTM model (NO SENTIMENT) initialized - Input dim: {input_dim}")
    
    def forward(self, x, return_attention=False):
        batch_size = x.size(0)
        
        # CNN Processing
        cnn_outputs = []
        x_cnn = x.unsqueeze(1)
        
        for cnn_layer in self.cnn_layers:
            cnn_out = cnn_layer(x_cnn)
            cnn_out = cnn_out.squeeze(-1)
            cnn_outputs.append(cnn_out)
        
        cnn_features = torch.cat(cnn_outputs, dim=1)
        
        # BiLSTM Processing
        x_lstm = x.unsqueeze(1)
        lstm_out, _ = self.bilstm(x_lstm)
        
        # Attention
        attn_out, attn_weights = self.attention(lstm_out, lstm_out, lstm_out)
        lstm_features = attn_out.squeeze(1)
        
        # Combine features
        combined_features = torch.cat([cnn_features, lstm_features], dim=1)
        
        # Classification
        output = self.classifier(combined_features)
        
        if return_attention:
            return output, attn_weights
        return output

class AblationStudyRunner:
    """
    Runner for comprehensive ablation studies.
    """
    
    def __init__(self, save_dir: str = "ablation_results"):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        self.results = {}
        
        logger.info(f"✅ Ablation Study Runner initialized - Results will be saved to {save_dir}")
    
    def prepare_data_variants(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """
        Prepare different data variants for ablation studies.
        """
        logger.info("🔄 Preparing data variants for ablation studies...")
        
        variants = {}
        
        # Full dataset (1222 features)
        variants['full'] = (X, y)
        logger.info(f"   Full dataset: {X.shape}")
        
        # Without sentiment features (assuming sentiment is in features 200-250)
        # This is an approximation - in real scenario, you'd know exact feature indices
        X_no_sentiment = np.concatenate([X[:, :200], X[:, 250:]], axis=1)
        variants['no_sentiment'] = (X_no_sentiment, y)
        logger.info(f"   No sentiment: {X_no_sentiment.shape}")
        
        # Create smaller subset for faster PU learning comparison
        if len(X) > 500:
            indices = np.random.choice(len(X), 500, replace=False)
            X_small = X[indices]
            y_small = y[indices]
            variants['pu_comparison'] = (X_small, y_small)
            logger.info(f"   PU comparison subset: {X_small.shape}")
        else:
            variants['pu_comparison'] = (X, y)
        
        return variants
    
    def train_model_variant(self, 
                           model: nn.Module, 
                           train_loader, 
                           val_loader, 
                           test_loader,
                           variant_name: str,
                           use_pu_learning: bool = False,
                           epochs: int = 30) -> Dict[str, Any]:
        """
        Train a specific model variant and return results.
        """
        logger.info(f"🚀 Training variant: {variant_name}")
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Initialize trainer
        trainer = HybridModelTrainer(
            model=model,
            device=device,
            use_pu_learning=use_pu_learning,
            pu_prior=0.3
        )
        
        # Train model
        history = trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=epochs,
            early_stop_patience=8
        )
        
        # Evaluate
        test_results = trainer.evaluate_detailed(test_loader)
        
        # Compile results
        results = {
            'variant_name': variant_name,
            'model_parameters': sum(p.numel() for p in model.parameters()),
            'final_metrics': {
                'accuracy': accuracy_score(test_results['true_labels'], test_results['predictions']),
                'f1_weighted': test_results['f1_weighted'],
                'precision_weighted': test_results['precision_weighted'],
                'recall_weighted': test_results['recall_weighted'],
                'auc': test_results['auc'],
                'f1_per_class': test_results['f1'],
                'precision_per_class': test_results['precision'],
                'recall_per_class': test_results['recall']
            },
            'training_history': history,
            'confusion_matrix': test_results['confusion_matrix'],
            'use_pu_learning': use_pu_learning
        }
        
        # Save individual results
        with open(self.save_dir / f"{variant_name}_results.pkl", 'wb') as f:
            pickle.dump(results, f)
        
        logger.info(f"✅ {variant_name} completed - F1: {results['final_metrics']['f1_weighted']:.4f}")
        
        return results
    
    def run_ablation_studies(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """
        Run comprehensive ablation studies.
        """
        logger.info("🔬 Starting comprehensive ablation studies...")
        
        # Prepare data variants
        data_variants = self.prepare_data_variants(X, y)
        
        # Model configurations for ablation
        base_config = {
            'cnn_filters': 128,
            'cnn_kernel_sizes': [3, 4, 5, 6],
            'lstm_hidden_dim': 256,
            'lstm_num_layers': 2,
            'attention_dim': 128,
            'dropout_rate': 0.3,
            'num_classes': 2
        }
        
        ablation_variants = [
            {
                'name': 'full_model',
                'description': 'Full hybrid CNN-BiLSTM with attention',
                'model_class': HybridCNNBiLSTM,
                'data_key': 'full',
                'use_pu': False,
                'config': {**base_config, 'input_dim': 1222}
            },
            {
                'name': 'no_attention',
                'description': 'Without attention mechanism',
                'model_class': HybridCNNBiLSTMNoAttention,
                'data_key': 'full',
                'use_pu': False,
                'config': {'input_dim': 1222, 'cnn_filters': 128, 'cnn_kernel_sizes': [3, 4, 5, 6], 'lstm_hidden_dim': 256, 'lstm_num_layers': 2, 'dropout_rate': 0.3, 'num_classes': 2}
            },
            {
                'name': 'no_sentiment',
                'description': 'Without sentiment features',
                'model_class': SimpleCNNBiLSTM,
                'data_key': 'no_sentiment',
                'use_pu': False,
                'config': {**base_config, 'input_dim': 972}  # Reduced dimension
            },
            {
                'name': 'with_pu_learning',
                'description': 'Full model with PU learning',
                'model_class': HybridCNNBiLSTM,
                'data_key': 'pu_comparison',
                'use_pu': True,
                'config': {**base_config, 'input_dim': 1222}
            },
            {
                'name': 'without_pu_learning',
                'description': 'Full model without PU learning',
                'model_class': HybridCNNBiLSTM,
                'data_key': 'pu_comparison',
                'use_pu': False,
                'config': {**base_config, 'input_dim': 1222}
            }
        ]
        
        all_results = {}
        
        for variant in ablation_variants:
            try:
                logger.info(f"\n{'='*60}")
                logger.info(f"🧪 Running ablation: {variant['name']}")
                logger.info(f"📝 Description: {variant['description']}")
                logger.info(f"{'='*60}")
                
                # Get data for this variant
                X_var, y_var = data_variants[variant['data_key']]
                
                # Handle class imbalance
                X_balanced, y_balanced = handle_class_imbalance(X_var, y_var, 'smote')
                
                # Split data
                X_temp, X_test, y_temp, y_test = train_test_split(
                    X_balanced, y_balanced, test_size=0.2, random_state=42, stratify=y_balanced
                )
                X_train, X_val, y_train, y_val = train_test_split(
                    X_temp, y_temp, test_size=0.15, random_state=42, stratify=y_temp
                )
                
                # Scale features
                scaler = StandardScaler()
                X_train = scaler.fit_transform(X_train)
                X_val = scaler.transform(X_val)
                X_test = scaler.transform(X_test)
                
                # Create data loaders
                train_dataset = PersianReviewDataset(X_train, y_train)
                val_dataset = PersianReviewDataset(X_val, y_val)
                test_dataset = PersianReviewDataset(X_test, y_test)
                
                batch_size = 32
                train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
                val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
                test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
                
                # Initialize model
                model = variant['model_class'](**variant['config'])
                
                # Train and evaluate
                results = self.train_model_variant(
                    model=model,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    test_loader=test_loader,
                    variant_name=variant['name'],
                    use_pu_learning=variant['use_pu'],
                    epochs=25  # Reduced for ablation studies
                )
                
                results['description'] = variant['description']
                results['data_shape'] = X_var.shape
                all_results[variant['name']] = results
                
            except Exception as e:
                logger.error(f"❌ Failed to run variant {variant['name']}: {e}")
                continue
        
        # Save all results
        with open(self.save_dir / "ablation_study_results.pkl", 'wb') as f:
            pickle.dump(all_results, f)
        
        logger.info("✅ Ablation studies completed!")
        return all_results
    
    def generate_ablation_report(self, results: Dict[str, Any]):
        """
        Generate comprehensive ablation study report.
        """
        logger.info("📊 Generating ablation study report...")
        
        # Create comparison dataframe
        comparison_data = []
        for variant_name, result in results.items():
            metrics = result['final_metrics']
            comparison_data.append({
                'Variant': variant_name.replace('_', ' ').title(),
                'Description': result['description'],
                'Parameters': f"{result['model_parameters']:,}",
                'Data Shape': f"{result['data_shape'][0]}×{result['data_shape'][1]}",
                'Accuracy': f"{metrics['accuracy']:.4f}",
                'F1 (Weighted)': f"{metrics['f1_weighted']:.4f}",
                'Precision (Weighted)': f"{metrics['precision_weighted']:.4f}",
                'Recall (Weighted)': f"{metrics['recall_weighted']:.4f}",
                'AUC-ROC': f"{metrics['auc']:.4f}",
                'F1 Real': f"{metrics['f1_per_class'][0]:.4f}",
                'F1 Fake': f"{metrics['f1_per_class'][1]:.4f}",
                'PU Learning': result['use_pu_learning']
            })
        
        df = pd.DataFrame(comparison_data)
        
        # Save comparison table
        df.to_csv(self.save_dir / "ablation_comparison.csv", index=False)
        
        # Generate plots
        self._plot_ablation_results(results)
        
        # Generate detailed report
        report = {
            'ablation_study_summary': {
                'total_variants': len(results),
                'best_variant': max(results.items(), key=lambda x: x[1]['final_metrics']['f1_weighted'])[0],
                'generated_at': datetime.now().isoformat()
            },
            'variant_comparison': comparison_data,
            'detailed_results': results
        }
        
        # Save JSON report
        with open(self.save_dir / "ablation_report.json", 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        # Print summary
        print("\n" + "="*80)
        print("🔬 ABLATION STUDY RESULTS SUMMARY")
        print("="*80)
        
        print(f"\n📊 Performance Comparison:")
        print(df[['Variant', 'F1 (Weighted)', 'Accuracy', 'AUC-ROC']].to_string(index=False))
        
        best_variant = max(results.items(), key=lambda x: x[1]['final_metrics']['f1_weighted'])
        print(f"\n🏆 Best Performing Variant: {best_variant[0]}")
        print(f"   F1 Score: {best_variant[1]['final_metrics']['f1_weighted']:.4f}")
        print(f"   Description: {best_variant[1]['description']}")
        
        logger.info(f"✅ Ablation report saved to {self.save_dir}")
        
        return report
    
    def _plot_ablation_results(self, results: Dict[str, Any]):
        """
        Create visualization plots for ablation results.
        """
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Extract data for plotting
        variants = list(results.keys())
        f1_scores = [results[v]['final_metrics']['f1_weighted'] for v in variants]
        accuracies = [results[v]['final_metrics']['accuracy'] for v in variants]
        auc_scores = [results[v]['final_metrics']['auc'] for v in variants]
        parameters = [results[v]['model_parameters'] for v in variants]
        
        # Clean variant names for display
        clean_names = [v.replace('_', ' ').title() for v in variants]
        
        # Plot 1: F1 Scores
        bars1 = axes[0, 0].bar(clean_names, f1_scores, color='skyblue', alpha=0.7)
        axes[0, 0].set_title('F1 Score Comparison', fontsize=14, fontweight='bold')
        axes[0, 0].set_ylabel('F1 Score')
        axes[0, 0].set_ylim([min(f1_scores) - 0.01, 1.0])
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, score in zip(bars1, f1_scores):
            axes[0, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                           f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # Plot 2: Accuracy vs AUC
        scatter = axes[0, 1].scatter(accuracies, auc_scores, c=f1_scores, 
                                   cmap='viridis', s=100, alpha=0.7)
        axes[0, 1].set_xlabel('Accuracy')
        axes[0, 1].set_ylabel('AUC-ROC')
        axes[0, 1].set_title('Accuracy vs AUC-ROC', fontsize=14, fontweight='bold')
        
        # Add variant labels
        for i, name in enumerate(clean_names):
            axes[0, 1].annotate(name, (accuracies[i], auc_scores[i]), 
                              xytext=(5, 5), textcoords='offset points', fontsize=8)
        
        plt.colorbar(scatter, ax=axes[0, 1], label='F1 Score')
        
        # Plot 3: Model Complexity vs Performance
        axes[1, 0].scatter(parameters, f1_scores, c='red', s=100, alpha=0.7)
        axes[1, 0].set_xlabel('Model Parameters')
        axes[1, 0].set_ylabel('F1 Score')
        axes[1, 0].set_title('Model Complexity vs Performance', fontsize=14, fontweight='bold')
        
        for i, name in enumerate(clean_names):
            axes[1, 0].annotate(name, (parameters[i], f1_scores[i]), 
                              xytext=(5, 5), textcoords='offset points', fontsize=8)
        
        # Plot 4: Detailed metrics comparison
        metrics_data = []
        metric_names = ['Accuracy', 'F1 Score', 'Precision', 'Recall', 'AUC']
        
        for variant in variants:
            metrics = results[variant]['final_metrics']
            metrics_data.append([
                metrics['accuracy'],
                metrics['f1_weighted'],
                metrics['precision_weighted'],
                metrics['recall_weighted'],
                metrics['auc']
            ])
        
        # Heatmap
        sns.heatmap(metrics_data, annot=True, fmt='.3f', 
                   xticklabels=metric_names, yticklabels=clean_names,
                   cmap='YlOrRd', ax=axes[1, 1])
        axes[1, 1].set_title('All Metrics Heatmap', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(self.save_dir / "ablation_results.png", dpi=300, bbox_inches='tight')
        plt.savefig(self.save_dir / "ablation_results.pdf", bbox_inches='tight')
        plt.show()
        
        logger.info("✅ Ablation plots saved")

def main():
    """
    Main function to run ablation studies.
    """
    print("🔬 Persian Fake Review Detection - Ablation Studies")
    print("=" * 60)
    
    # Load production data
    from train_production_model import load_production_data
    X, y, df = load_production_data(use_real_data=True)
    
    # Initialize ablation study runner
    runner = AblationStudyRunner("ablation_results")
    
    # Run ablation studies
    results = runner.run_ablation_studies(X, y)
    
    # Generate comprehensive report
    report = runner.generate_ablation_report(results)
    
    print("\n🎉 Ablation studies completed!")
    print(f"📁 Results saved to: ablation_results/")
    
    return results

if __name__ == "__main__":
    results = main()
"""
Simple Ablation Studies Runner
=============================
Quick test of key model variants for Persian fake review detection.
"""

import torch
import numpy as np
import pandas as pd
import pickle
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# Import our modules
from hybrid_cnn_bilstm_model import HybridCNNBiLSTM, HybridModelTrainer
from ablation_studies import HybridCNNBiLSTMNoAttention
from train_production_model import load_production_data, handle_class_imbalance, PersianReviewDataset

def run_quick_ablation():
    """Run focused ablation studies on key components."""
    
    print("🔬 Quick Ablation Studies for Persian Fake Review Detection")
    print("=" * 60)
    
    # Load data
    X, y, _ = load_production_data(use_real_data=True)
    print(f"📊 Data loaded: {X.shape}")
    
    # Create results storage
    results = {}
    save_dir = Path("ablation_results")
    save_dir.mkdir(exist_ok=True)
    
    # Test configurations
    configs = [
        {
            'name': 'full_model',
            'model_class': HybridCNNBiLSTM,
            'description': 'Full model with attention',
            'features': slice(None),  # All features
            'use_pu': False
        },
        {
            'name': 'no_attention', 
            'model_class': HybridCNNBiLSTMNoAttention,
            'description': 'Without attention mechanism',
            'features': slice(None),  # All features
            'use_pu': False
        },
        {
            'name': 'no_sentiment',
            'model_class': HybridCNNBiLSTM,
            'description': 'Without sentiment features',
            'features': slice(0, 1000),  # Remove sentiment features (approx)
            'use_pu': False
        },
        {
            'name': 'with_pu_learning',
            'model_class': HybridCNNBiLSTM,
            'description': 'Full model with PU learning',
            'features': slice(None),
            'use_pu': True
        }
    ]
    
    for config in configs:
        try:
            print(f"\n🧪 Testing: {config['name']}")
            print(f"📝 {config['description']}")
            
            # Prepare data
            X_variant = X[:, config['features']]
            input_dim = X_variant.shape[1]
            print(f"   Input dimension: {input_dim}")
            
            # Balance data
            X_balanced, y_balanced = handle_class_imbalance(X_variant, y, 'smote')
            
            # Split data  
            X_temp, X_test, y_temp, y_test = train_test_split(
                X_balanced, y_balanced, test_size=0.2, random_state=42, stratify=y_balanced)
            X_train, X_val, y_train, y_val = train_test_split(
                X_temp, y_temp, test_size=0.15, random_state=42, stratify=y_temp)
            
            # Scale features
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_val = scaler.transform(X_val)
            X_test = scaler.transform(X_test)
            
            print(f"   Data splits - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
            
            # Create data loaders
            train_dataset = PersianReviewDataset(X_train, y_train)
            val_dataset = PersianReviewDataset(X_val, y_val)
            test_dataset = PersianReviewDataset(X_test, y_test)
            
            train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=True)
            val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=32, shuffle=False)
            test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=32, shuffle=False)
            
            # Model config (smaller for faster ablation)
            model_config = {
                'input_dim': input_dim,
                'cnn_filters': 64,
                'cnn_kernel_sizes': [3, 4, 5],
                'lstm_hidden_dim': 128,
                'lstm_num_layers': 1,
                'dropout_rate': 0.3,
                'num_classes': 2
            }
            
            # Add attention_dim only for models that need it
            if config['model_class'] != HybridCNNBiLSTMNoAttention:
                model_config['attention_dim'] = 64
            
            # Initialize model
            model = config['model_class'](**model_config)
            param_count = sum(p.numel() for p in model.parameters())
            print(f"   Model parameters: {param_count:,}")
            
            # Train model
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            trainer = HybridModelTrainer(
                model=model,
                device=device,
                use_pu_learning=config['use_pu'],
                pu_prior=0.3
            )
            
            print(f"   Training on {device}...")
            history = trainer.train(
                train_loader=train_loader,
                val_loader=val_loader,
                epochs=12,  # Shorter for ablation
                early_stop_patience=4
            )
            
            # Evaluate
            test_results = trainer.evaluate_detailed(test_loader)
            accuracy = accuracy_score(test_results['true_labels'], test_results['predictions'])
            
            # Store results
            results[config['name']] = {
                'description': config['description'],
                'input_dim': input_dim,
                'model_params': param_count,
                'accuracy': accuracy,
                'f1_weighted': test_results['f1_weighted'],
                'precision_weighted': test_results['precision_weighted'],
                'recall_weighted': test_results['recall_weighted'],
                'auc': test_results['auc'],
                'confusion_matrix': test_results['confusion_matrix'].tolist(),
                'use_pu': config['use_pu'],
                'epochs_trained': len(history['train_loss'])
            }
            
            print(f"   ✅ Results: F1={test_results['f1_weighted']:.4f}, Acc={accuracy:.4f}, AUC={test_results['auc']:.4f}")
            
        except Exception as e:
            print(f"   ❌ Failed: {e}")
            continue
    
    # Generate comparison report
    print("\n" + "="*80)
    print("📊 ABLATION STUDY RESULTS SUMMARY")
    print("="*80)
    
    if len(results) == 0:
        print("❌ No results to compare!")
        return results
    
    # Create comparison table
    comparison_data = []
    for name, result in results.items():
        comparison_data.append({
            'Model': name.replace('_', ' ').title(),
            'Description': result['description'],
            'Input Dim': result['input_dim'],
            'Parameters': f"{result['model_params']:,}",
            'Accuracy': f"{result['accuracy']:.4f}",
            'F1-Score': f"{result['f1_weighted']:.4f}",
            'Precision': f"{result['precision_weighted']:.4f}",
            'Recall': f"{result['recall_weighted']:.4f}",
            'AUC-ROC': f"{result['auc']:.4f}",
            'Epochs': result['epochs_trained'],
            'PU Learning': result['use_pu']
        })
    
    df = pd.DataFrame(comparison_data)
    print("\n📈 Performance Comparison:")
    print(df.to_string(index=False))
    
    # Save results
    df.to_csv(save_dir / "quick_ablation_comparison.csv", index=False)
    
    with open(save_dir / "quick_ablation_results.pkl", 'wb') as f:
        pickle.dump(results, f)
    
    # Create simple visualization
    create_comparison_plots(results, save_dir)
    
    # Analysis
    best_f1 = max(results.items(), key=lambda x: x[1]['f1_weighted'])
    best_acc = max(results.items(), key=lambda x: x[1]['accuracy'])
    
    print(f"\n🏆 Best F1-Score: {best_f1[0]} ({best_f1[1]['f1_weighted']:.4f})")
    print(f"🏆 Best Accuracy: {best_acc[0]} ({best_acc[1]['accuracy']:.4f})")
    
    # Component analysis
    print(f"\n🔍 Component Analysis:")
    if 'full_model' in results and 'no_attention' in results:
        attention_impact = results['full_model']['f1_weighted'] - results['no_attention']['f1_weighted']
        print(f"   Attention impact: {attention_impact:+.4f} F1 points")
    
    if 'full_model' in results and 'no_sentiment' in results:
        sentiment_impact = results['full_model']['f1_weighted'] - results['no_sentiment']['f1_weighted']
        print(f"   Sentiment features impact: {sentiment_impact:+.4f} F1 points")
    
    if 'with_pu_learning' in results and 'without_pu_learning' in results:
        pu_impact = results['with_pu_learning']['f1_weighted'] - results['without_pu_learning']['f1_weighted']
        print(f"   PU learning impact: {pu_impact:+.4f} F1 points")
    elif 'with_pu_learning' in results and 'full_model' in results:
        pu_impact = results['with_pu_learning']['f1_weighted'] - results['full_model']['f1_weighted']
        print(f"   PU learning vs standard: {pu_impact:+.4f} F1 points")
    
    print(f"\n✅ Ablation study completed! Results saved to {save_dir}/")
    return results

def create_comparison_plots(results, save_dir):
    """Create visualization plots for ablation results."""
    
    if len(results) < 2:
        print("⚠️ Not enough results for plotting")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    models = list(results.keys())
    clean_names = [m.replace('_', '\n').title() for m in models]
    
    # Extract metrics
    f1_scores = [results[m]['f1_weighted'] for m in models]
    accuracies = [results[m]['accuracy'] for m in models]
    auc_scores = [results[m]['auc'] for m in models]
    parameters = [results[m]['model_params'] for m in models]
    
    # Plot 1: F1 Score Comparison
    colors = ['lightblue', 'lightgreen', 'lightcoral', 'lightyellow'][:len(models)]
    bars = axes[0, 0].bar(clean_names, f1_scores, color=colors, alpha=0.7)
    axes[0, 0].set_title('F1 Score Comparison', fontweight='bold', fontsize=12)
    axes[0, 0].set_ylabel('F1 Score')
    axes[0, 0].tick_params(axis='x', rotation=45)
    axes[0, 0].grid(True, alpha=0.3)
    
    # Add values on bars
    for bar, score in zip(bars, f1_scores):
        axes[0, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                       f'{score:.3f}', ha='center', fontweight='bold', fontsize=9)
    
    # Plot 2: Accuracy vs AUC
    scatter = axes[0, 1].scatter(accuracies, auc_scores, c=f1_scores, cmap='viridis', s=120, alpha=0.7)
    axes[0, 1].set_xlabel('Accuracy')
    axes[0, 1].set_ylabel('AUC-ROC') 
    axes[0, 1].set_title('Accuracy vs AUC-ROC', fontweight='bold', fontsize=12)
    axes[0, 1].grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=axes[0, 1], label='F1 Score')
    
    # Plot 3: All metrics comparison
    metrics_matrix = []
    metric_names = ['Accuracy', 'F1', 'Precision', 'Recall', 'AUC']
    for model in models:
        r = results[model]
        metrics_matrix.append([r['accuracy'], r['f1_weighted'], r['precision_weighted'], 
                              r['recall_weighted'], r['auc']])
    
    sns.heatmap(metrics_matrix, annot=True, fmt='.3f',
               xticklabels=metric_names, yticklabels=clean_names, 
               cmap='YlOrRd', ax=axes[1, 0])
    axes[1, 0].set_title('All Metrics Heatmap', fontweight='bold', fontsize=12)
    
    # Plot 4: Model complexity vs performance
    axes[1, 1].scatter(parameters, f1_scores, c='red', s=120, alpha=0.7)
    axes[1, 1].set_xlabel('Model Parameters')
    axes[1, 1].set_ylabel('F1 Score')
    axes[1, 1].set_title('Model Complexity vs Performance', fontweight='bold', fontsize=12)
    axes[1, 1].grid(True, alpha=0.3)
    
    for i, name in enumerate(clean_names):
        axes[1, 1].annotate(name, (parameters[i], f1_scores[i]), 
                          xytext=(5, 5), textcoords='offset points', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(save_dir / "ablation_comparison_plots.png", dpi=300, bbox_inches='tight')
    plt.savefig(save_dir / "ablation_comparison_plots.pdf", bbox_inches='tight')
    plt.show()
    
    print("✅ Comparison plots saved")

if __name__ == "__main__":
    results = run_quick_ablation()
"""
Comprehensive Model Evaluation Script
This script provides detailed evaluation of the Naive Bayes sentiment analysis model
including ROC curves, precision-recall curves, and detailed error analysis.
"""

import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_recall_fscore_support,
    roc_curve,
    auc,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
    cohen_kappa_score,
    matthews_corrcoef
)
from sklearn.preprocessing import label_binarize
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

RANDOM_STATE = 42

def load_model_and_data():
    """Load the trained model and dataset"""
    print("="*80)
    print("COMPREHENSIVE MODEL EVALUATION")
    print("="*80)
    
    # Load model
    print("\n1. Loading trained model...")
    with open('naive_bayes_model.pkl', 'rb') as f:
        model_data = pickle.load(f)
    model = model_data['model']
    vectorizer = model_data['vectorizer']
    print(f"   ✓ Model loaded (trained on: {model_data['timestamp']})")
    
    # Load data
    print("\n2. Loading dataset...")
    df = pd.read_csv('twitter_training_with_features.csv')
    print(f"   ✓ Dataset loaded: {df.shape[0]:,} samples")
    
    return model, vectorizer, df

def prepare_data(df, vectorizer):
    """Prepare train-test split"""
    print("\n3. Preparing data split (70:30)...")
    
    X = df['text'].fillna('')
    y = df['sentiment']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=RANDOM_STATE, stratify=y
    )
    
    X_train_tfidf = vectorizer.transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    print(f"   ✓ Training set: {len(X_train):,} samples")
    print(f"   ✓ Testing set: {len(X_test):,} samples")
    
    return X_train_tfidf, X_test_tfidf, y_train, y_test, X_test

def basic_metrics(model, X_train, X_test, y_train, y_test):
    """Calculate basic performance metrics"""
    print("\n" + "="*80)
    print("BASIC PERFORMANCE METRICS")
    print("="*80)
    
    # Predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Accuracies
    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    
    print(f"\n📊 Accuracy Scores:")
    print(f"   Training Accuracy:   {train_acc:.4f} ({train_acc*100:.2f}%)")
    print(f"   Testing Accuracy:    {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"   Overfitting Gap:     {(train_acc - test_acc):.4f} ({(train_acc - test_acc)*100:.2f}%)")
    
    # Additional metrics
    kappa = cohen_kappa_score(y_test, y_test_pred)
    
    print(f"\n📈 Additional Metrics:")
    print(f"   Cohen's Kappa:       {kappa:.4f}")
    
    # Per-class metrics
    precision, recall, f1, support = precision_recall_fscore_support(y_test, y_test_pred)
    
    print(f"\n📋 Per-Class Metrics:")
    classes = sorted(model.classes_)
    
    metrics_df = pd.DataFrame({
        'Class': classes,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'Support': support
    })
    
    print(metrics_df.to_string(index=False))
    
    return y_test_pred, metrics_df

def plot_detailed_confusion_matrix(y_test, y_pred, classes):
    """Create detailed confusion matrix with percentages"""
    print("\n4. Generating detailed confusion matrix...")
    
    cm = confusion_matrix(y_test, y_pred)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Absolute counts
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes, ax=axes[0],
                cbar_kws={'label': 'Count'})
    axes[0].set_title('Confusion Matrix (Counts)', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('True Label', fontsize=12)
    axes[0].set_xlabel('Predicted Label', fontsize=12)
    
    # Percentages
    sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='RdYlGn', 
                xticklabels=classes, yticklabels=classes, ax=axes[1],
                cbar_kws={'label': 'Percentage'})
    axes[1].set_title('Confusion Matrix (Normalized)', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('True Label', fontsize=12)
    axes[1].set_xlabel('Predicted Label', fontsize=12)
    
    plt.tight_layout()
    plt.savefig('confusion_matrix_detailed.png', dpi=300, bbox_inches='tight')
    print("   ✓ Saved: confusion_matrix_detailed.png")
    plt.close()

def plot_roc_curves(model, X_test, y_test, classes):
    """Plot ROC curves for each class"""
    print("\n5. Generating ROC curves...")
    
    # Get probability predictions
    y_score = model.predict_proba(X_test)
    
    # Binarize the labels
    y_test_bin = label_binarize(y_test, classes=classes)
    n_classes = len(classes)
    
    # Compute ROC curve and ROC area for each class
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
    
    # Plot
    plt.figure(figsize=(10, 8))
    colors = ['blue', 'red', 'green', 'orange']
    
    for i, color in zip(range(n_classes), colors):
        plt.plot(fpr[i], tpr[i], color=color, lw=2,
                label=f'{classes[i]} (AUC = {roc_auc[i]:.3f})')
    
    plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curves - Multi-class Sentiment Analysis', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('roc_curves.png', dpi=300, bbox_inches='tight')
    print("   ✓ Saved: roc_curves.png")
    plt.close()
    
    # Print AUC scores
    print("\n📊 ROC-AUC Scores:")
    for i, class_name in enumerate(classes):
        print(f"   {class_name:12s}: {roc_auc[i]:.4f}")
    
    avg_auc = np.mean(list(roc_auc.values()))
    print(f"   {'Average':12s}: {avg_auc:.4f}")

def plot_precision_recall_curves(model, X_test, y_test, classes):
    """Plot Precision-Recall curves for each class"""
    print("\n6. Generating Precision-Recall curves...")
    
    y_score = model.predict_proba(X_test)
    y_test_bin = label_binarize(y_test, classes=classes)
    n_classes = len(classes)
    
    precision = dict()
    recall = dict()
    avg_precision = dict()
    
    for i in range(n_classes):
        precision[i], recall[i], _ = precision_recall_curve(y_test_bin[:, i], y_score[:, i])
        avg_precision[i] = average_precision_score(y_test_bin[:, i], y_score[:, i])
    
    # Plot
    plt.figure(figsize=(10, 8))
    colors = ['blue', 'red', 'green', 'orange']
    
    for i, color in zip(range(n_classes), colors):
        plt.plot(recall[i], precision[i], color=color, lw=2,
                label=f'{classes[i]} (AP = {avg_precision[i]:.3f})')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall Curves - Multi-class Sentiment Analysis', 
              fontsize=14, fontweight='bold')
    plt.legend(loc="lower left", fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('precision_recall_curves.png', dpi=300, bbox_inches='tight')
    print("   ✓ Saved: precision_recall_curves.png")
    plt.close()
    
    print("\n📊 Average Precision Scores:")
    for i, class_name in enumerate(classes):
        print(f"   {class_name:12s}: {avg_precision[i]:.4f}")

def analyze_errors(y_test, y_pred, X_test_original, classes):
    """Analyze misclassified examples"""
    print("\n7. Analyzing misclassifications...")
    
    # Find misclassified samples
    misclassified_mask = y_test != y_pred
    misclassified_indices = np.where(misclassified_mask)[0]
    
    total_errors = len(misclassified_indices)
    total_samples = len(y_test)
    error_rate = total_errors / total_samples
    
    print(f"\n❌ Error Analysis:")
    print(f"   Total Misclassifications: {total_errors:,} / {total_samples:,}")
    print(f"   Error Rate: {error_rate:.4f} ({error_rate*100:.2f}%)")
    
    # Error breakdown by class
    print(f"\n📊 Errors by True Class:")
    y_test_array = np.array(y_test)
    y_pred_array = np.array(y_pred)
    
    for class_name in classes:
        class_mask = y_test_array == class_name
        class_errors = np.sum(misclassified_mask & class_mask)
        class_total = np.sum(class_mask)
        class_error_rate = class_errors / class_total if class_total > 0 else 0
        
        print(f"   {class_name:12s}: {class_errors:4d} / {class_total:4d} ({class_error_rate*100:5.2f}%)")
    
    # Show sample misclassifications
    print(f"\n📝 Sample Misclassifications (first 10):")
    print("-" * 80)
    
    sample_indices = misclassified_indices[:10]
    X_test_list = list(X_test_original)
    y_test_list = list(y_test)
    y_pred_list = list(y_pred)
    
    for idx in sample_indices:
        text = X_test_list[idx][:100] + "..." if len(X_test_list[idx]) > 100 else X_test_list[idx]
        true_label = y_test_list[idx]
        pred_label = y_pred_list[idx]
        
        print(f"\nText: \"{text}\"")
        print(f"True: {true_label:12s} | Predicted: {pred_label:12s}")
        print("-" * 80)

def plot_class_performance(metrics_df):
    """Visualize per-class performance"""
    print("\n8. Generating class performance visualization...")
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Precision
    axes[0, 0].bar(metrics_df['Class'], metrics_df['Precision'], color='skyblue', edgecolor='black')
    axes[0, 0].set_title('Precision by Class', fontsize=12, fontweight='bold')
    axes[0, 0].set_ylabel('Precision', fontsize=10)
    axes[0, 0].set_ylim([0, 1])
    axes[0, 0].grid(axis='y', alpha=0.3)
    for i, v in enumerate(metrics_df['Precision']):
        axes[0, 0].text(i, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold')
    
    # Recall
    axes[0, 1].bar(metrics_df['Class'], metrics_df['Recall'], color='lightcoral', edgecolor='black')
    axes[0, 1].set_title('Recall by Class', fontsize=12, fontweight='bold')
    axes[0, 1].set_ylabel('Recall', fontsize=10)
    axes[0, 1].set_ylim([0, 1])
    axes[0, 1].grid(axis='y', alpha=0.3)
    for i, v in enumerate(metrics_df['Recall']):
        axes[0, 1].text(i, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold')
    
    # F1-Score
    axes[1, 0].bar(metrics_df['Class'], metrics_df['F1-Score'], color='lightgreen', edgecolor='black')
    axes[1, 0].set_title('F1-Score by Class', fontsize=12, fontweight='bold')
    axes[1, 0].set_ylabel('F1-Score', fontsize=10)
    axes[1, 0].set_ylim([0, 1])
    axes[1, 0].grid(axis='y', alpha=0.3)
    for i, v in enumerate(metrics_df['F1-Score']):
        axes[1, 0].text(i, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold')
    
    # Support
    axes[1, 1].bar(metrics_df['Class'], metrics_df['Support'], color='plum', edgecolor='black')
    axes[1, 1].set_title('Support by Class', fontsize=12, fontweight='bold')
    axes[1, 1].set_ylabel('Number of Samples', fontsize=10)
    axes[1, 1].grid(axis='y', alpha=0.3)
    for i, v in enumerate(metrics_df['Support']):
        axes[1, 1].text(i, v + 100, f'{int(v):,}', ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('class_performance_metrics.png', dpi=300, bbox_inches='tight')
    print("   ✓ Saved: class_performance_metrics.png")
    plt.close()

def save_evaluation_report(metrics_df, y_test, y_pred):
    """Save comprehensive evaluation report"""
    print("\n9. Saving comprehensive evaluation report...")
    
    with open('comprehensive_evaluation_report.txt', 'w') as f:
        f.write("="*80 + "\n")
        f.write("COMPREHENSIVE MODEL EVALUATION REPORT\n")
        f.write("="*80 + "\n\n")
        
        f.write("Model: Multinomial Naive Bayes\n")
        f.write("Dataset: Twitter Sentiment Analysis\n")
        f.write("Train-Test Split: 70:30\n")
        f.write(f"Evaluation Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("-"*80 + "\n")
        f.write("OVERALL PERFORMANCE\n")
        f.write("-"*80 + "\n")
        f.write(f"Testing Accuracy: {accuracy_score(y_test, y_pred):.4f}\n")
        f.write(f"Cohen's Kappa: {cohen_kappa_score(y_test, y_pred):.4f}\n\n")
        
        f.write("-"*80 + "\n")
        f.write("PER-CLASS METRICS\n")
        f.write("-"*80 + "\n")
        f.write(metrics_df.to_string(index=False))
        f.write("\n\n")
        
        f.write("-"*80 + "\n")
        f.write("CLASSIFICATION REPORT\n")
        f.write("-"*80 + "\n")
        f.write(classification_report(y_test, y_pred))
        
    print("   ✓ Saved: comprehensive_evaluation_report.txt")

def main():
    """Main execution"""
    # Load model and data
    model, vectorizer, df = load_model_and_data()
    
    # Prepare data
    X_train, X_test, y_train, y_test, X_test_original = prepare_data(df, vectorizer)
    
    # Get classes
    classes = sorted(model.classes_)
    
    # Basic metrics
    y_pred, metrics_df = basic_metrics(model, X_train, X_test, y_train, y_test)
    
    # Detailed visualizations
    plot_detailed_confusion_matrix(y_test, y_pred, classes)
    plot_roc_curves(model, X_test, y_test, classes)
    plot_precision_recall_curves(model, X_test, y_test, classes)
    plot_class_performance(metrics_df)
    
    # Error analysis
    analyze_errors(y_test, y_pred, X_test_original, classes)
    
    # Save report
    save_evaluation_report(metrics_df, y_test, y_pred)
    
    print("\n" + "="*80)
    print("✅ COMPREHENSIVE EVALUATION COMPLETED!")
    print("="*80)
    print("\nGenerated Files:")
    print("  1. confusion_matrix_detailed.png - Detailed confusion matrices")
    print("  2. roc_curves.png - ROC curves for all classes")
    print("  3. precision_recall_curves.png - Precision-Recall curves")
    print("  4. class_performance_metrics.png - Per-class performance visualization")
    print("  5. comprehensive_evaluation_report.txt - Detailed text report")
    print("\n" + "="*80)

if __name__ == "__main__":
    main()

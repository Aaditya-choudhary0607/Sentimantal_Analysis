"""
Detailed Error Analysis Script
This script performs in-depth analysis of wrong predictions from the sentiment analysis model,
examining at least 10 misclassified examples with detailed insights.
"""

import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

RANDOM_STATE = 42

def load_model_and_data():
    """Load the trained model and dataset"""
    print("="*100)
    print("DETAILED ERROR ANALYSIS - WRONG PREDICTIONS")
    print("="*100)
    
    # Load model
    print("\n[1/5] Loading trained model...")
    with open('naive_bayes_model.pkl', 'rb') as f:
        model_data = pickle.load(f)
    model = model_data['model']
    vectorizer = model_data['vectorizer']
    print(f"      ✓ Model loaded successfully")
    
    # Load data
    print("\n[2/5] Loading dataset...")
    df = pd.read_csv('twitter_training_with_features.csv')
    print(f"      ✓ Dataset loaded: {df.shape[0]:,} samples")
    
    return model, vectorizer, df

def prepare_data_and_predict(model, vectorizer, df):
    """Prepare data and make predictions"""
    print("\n[3/5] Preparing data and making predictions...")
    
    X = df['text'].fillna('')
    y = df['sentiment']
    
    # Split data (same as training)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=RANDOM_STATE, stratify=y
    )
    
    # Transform to TF-IDF
    X_test_tfidf = vectorizer.transform(X_test)
    
    # Make predictions
    y_pred = model.predict(X_test_tfidf)
    y_pred_proba = model.predict_proba(X_test_tfidf)
    
    print(f"      ✓ Predictions completed for {len(X_test):,} test samples")
    
    return X_test, y_test, y_pred, y_pred_proba, model.classes_

def find_misclassifications(X_test, y_test, y_pred, y_pred_proba, classes):
    """Identify and categorize misclassifications"""
    print("\n[4/5] Identifying misclassifications...")
    
    # Create DataFrame with all information
    results_df = pd.DataFrame({
        'text': X_test.values,
        'true_label': y_test.values,
        'predicted_label': y_pred,
        'is_correct': y_test.values == y_pred
    })
    
    # Add probability scores for each class
    for i, class_name in enumerate(classes):
        results_df[f'prob_{class_name}'] = y_pred_proba[:, i]
    
    # Add confidence (max probability)
    results_df['confidence'] = y_pred_proba.max(axis=1)
    
    # Add text length features
    results_df['text_length'] = results_df['text'].str.len()
    results_df['word_count'] = results_df['text'].str.split().str.len()
    
    # Filter misclassifications
    errors_df = results_df[~results_df['is_correct']].copy()
    
    print(f"      ✓ Found {len(errors_df):,} misclassifications out of {len(results_df):,} samples")
    print(f"      ✓ Error rate: {len(errors_df)/len(results_df)*100:.2f}%")
    
    return errors_df, results_df

def analyze_error_patterns(errors_df, classes):
    """Analyze patterns in errors"""
    print("\n[5/5] Analyzing error patterns...")
    
    # Error confusion matrix
    error_cm = confusion_matrix(errors_df['true_label'], errors_df['predicted_label'], labels=classes)
    
    print("\n" + "="*100)
    print("ERROR ANALYSIS SUMMARY")
    print("="*100)
    
    # Overall statistics
    print(f"\n📊 Overall Error Statistics:")
    print(f"   Total Errors: {len(errors_df):,}")
    print(f"   Average Confidence on Errors: {errors_df['confidence'].mean():.4f}")
    print(f"   Median Confidence on Errors: {errors_df['confidence'].median():.4f}")
    print(f"   Average Text Length (errors): {errors_df['text_length'].mean():.1f} characters")
    print(f"   Average Word Count (errors): {errors_df['word_count'].mean():.1f} words")
    
    # Errors by true class
    print(f"\n📋 Errors by True Class:")
    for class_name in classes:
        class_errors = len(errors_df[errors_df['true_label'] == class_name])
        print(f"   {class_name:12s}: {class_errors:5,} errors")
    
    # Most common misclassification pairs
    print(f"\n🔄 Most Common Misclassification Patterns:")
    error_pairs = errors_df.groupby(['true_label', 'predicted_label']).size().sort_values(ascending=False)
    for (true_label, pred_label), count in error_pairs.head(10).items():
        print(f"   {true_label:12s} → {pred_label:12s}: {count:5,} times")
    
    return error_cm

def display_detailed_errors(errors_df, num_samples=10):
    """Display detailed analysis of specific error examples"""
    print("\n" + "="*100)
    print(f"DETAILED ANALYSIS OF {num_samples} WRONG PREDICTIONS")
    print("="*100)
    
    # Select diverse error samples
    # Strategy: Pick errors from different confusion pairs and confidence levels
    
    # Sort by confidence to get both high-confidence errors and low-confidence errors
    errors_sorted = errors_df.sort_values('confidence', ascending=False).reset_index(drop=True)
    
    # Get mix of high and low confidence errors
    high_conf_errors = errors_sorted.head(num_samples // 2)
    low_conf_errors = errors_sorted.tail(num_samples // 2)
    
    # Combine and take first num_samples
    sample_errors = pd.concat([high_conf_errors, low_conf_errors]).head(num_samples)
    
    for idx, (_, row) in enumerate(sample_errors.iterrows(), 1):
        print(f"\n{'='*100}")
        print(f"ERROR EXAMPLE #{idx}")
        print(f"{'='*100}")
        
        # Basic info
        print(f"\n📝 Text:")
        text = row['text']
        # Show full text if short, otherwise truncate
        if len(text) <= 200:
            print(f"   \"{text}\"")
        else:
            print(f"   \"{text[:200]}...\"")
            print(f"   [Full length: {len(text)} characters]")
        
        print(f"\n🎯 Classification:")
        print(f"   True Label:      {row['true_label']}")
        print(f"   Predicted Label: {row['predicted_label']}")
        print(f"   ❌ WRONG - Model predicted {row['predicted_label']} instead of {row['true_label']}")
        
        # Probability distribution
        print(f"\n📊 Model Confidence Scores:")
        prob_cols = [col for col in row.index if col.startswith('prob_')]
        probs = [(col.replace('prob_', ''), row[col]) for col in prob_cols]
        probs_sorted = sorted(probs, key=lambda x: x[1], reverse=True)
        
        for class_name, prob in probs_sorted:
            bar_length = int(prob * 50)
            bar = '█' * bar_length
            marker = ''
            if class_name == row['true_label']:
                marker = ' ← TRUE LABEL'
            elif class_name == row['predicted_label']:
                marker = ' ← PREDICTED'
            print(f"   {class_name:12s}: {prob:6.2%} {bar}{marker}")
        
        print(f"\n💡 Analysis:")
        print(f"   Overall Confidence: {row['confidence']:.2%}")
        
        # Confidence analysis
        if row['confidence'] > 0.7:
            print(f"   ⚠️  HIGH CONFIDENCE ERROR - Model was very confident but wrong!")
        elif row['confidence'] < 0.4:
            print(f"   ℹ️  LOW CONFIDENCE - Model was uncertain about this prediction")
        else:
            print(f"   ℹ️  MODERATE CONFIDENCE - Model had some uncertainty")
        
        # Text characteristics
        print(f"\n📏 Text Characteristics:")
        print(f"   Length: {row['text_length']} characters")
        print(f"   Words: {row['word_count']} words")
        
        # Possible reasons for error
        print(f"\n🔍 Possible Reasons for Misclassification:")
        reasons = []
        
        # Check if text is very short
        if row['word_count'] < 5:
            reasons.append("Very short text - limited context for classification")
        
        # Check if probabilities are close
        top_two_probs = sorted([p[1] for p in probs], reverse=True)[:2]
        if len(top_two_probs) >= 2 and (top_two_probs[0] - top_two_probs[1]) < 0.1:
            reasons.append("Close probability scores - ambiguous sentiment")
        
        # Check if true label had reasonable probability
        true_label_prob = row[f'prob_{row["true_label"]}']
        if true_label_prob > 0.25:
            reasons.append(f"True label had {true_label_prob:.1%} probability - model considered it but chose differently")
        
        # Specific confusion patterns
        if row['true_label'] == 'Neutral' and row['predicted_label'] in ['Positive', 'Negative']:
            reasons.append("Neutral vs Sentiment confusion - neutral texts often contain sentiment words")
        elif row['true_label'] in ['Positive', 'Negative'] and row['predicted_label'] == 'Neutral':
            reasons.append("Sentiment vs Neutral confusion - may lack strong sentiment indicators")
        elif row['true_label'] == 'Irrelevant':
            reasons.append("Irrelevant class confusion - these tweets may contain sentiment-like words")
        
        if reasons:
            for reason in reasons:
                print(f"   • {reason}")
        else:
            print(f"   • Complex case requiring deeper linguistic analysis")
        
        print(f"\n{'-'*100}")
    
    return sample_errors

def create_error_visualizations(errors_df, error_cm, classes):
    """Create visualizations for error analysis"""
    print("\n" + "="*100)
    print("GENERATING ERROR ANALYSIS VISUALIZATIONS")
    print("="*100)
    
    fig = plt.figure(figsize=(18, 12))
    
    # 1. Error Confusion Matrix (only misclassifications)
    ax1 = plt.subplot(2, 3, 1)
    sns.heatmap(error_cm, annot=True, fmt='d', cmap='Reds', 
                xticklabels=classes, yticklabels=classes, ax=ax1)
    ax1.set_title('Error Confusion Matrix\n(Only Misclassifications)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('True Label', fontsize=10)
    ax1.set_xlabel('Predicted Label', fontsize=10)
    
    # 2. Confidence Distribution for Errors
    ax2 = plt.subplot(2, 3, 2)
    ax2.hist(errors_df['confidence'], bins=30, color='coral', edgecolor='black', alpha=0.7)
    ax2.axvline(errors_df['confidence'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {errors_df["confidence"].mean():.3f}')
    ax2.axvline(errors_df['confidence'].median(), color='blue', linestyle='--', linewidth=2, label=f'Median: {errors_df["confidence"].median():.3f}')
    ax2.set_title('Confidence Distribution on Errors', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Confidence Score', fontsize=10)
    ax2.set_ylabel('Frequency', fontsize=10)
    ax2.legend()
    ax2.grid(alpha=0.3)
    
    # 3. Text Length Distribution for Errors
    ax3 = plt.subplot(2, 3, 3)
    ax3.hist(errors_df['text_length'], bins=30, color='lightblue', edgecolor='black', alpha=0.7)
    ax3.axvline(errors_df['text_length'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {errors_df["text_length"].mean():.0f}')
    ax3.set_title('Text Length Distribution (Errors)', fontsize=12, fontweight='bold')
    ax3.set_xlabel('Text Length (characters)', fontsize=10)
    ax3.set_ylabel('Frequency', fontsize=10)
    ax3.legend()
    ax3.grid(alpha=0.3)
    
    # 4. Word Count Distribution for Errors
    ax4 = plt.subplot(2, 3, 4)
    ax4.hist(errors_df['word_count'], bins=30, color='lightgreen', edgecolor='black', alpha=0.7)
    ax4.axvline(errors_df['word_count'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {errors_df["word_count"].mean():.1f}')
    ax4.set_title('Word Count Distribution (Errors)', fontsize=12, fontweight='bold')
    ax4.set_xlabel('Word Count', fontsize=10)
    ax4.set_ylabel('Frequency', fontsize=10)
    ax4.legend()
    ax4.grid(alpha=0.3)
    
    # 5. Errors by True Class
    ax5 = plt.subplot(2, 3, 5)
    error_counts = errors_df['true_label'].value_counts()
    colors_map = {'Irrelevant': 'gray', 'Negative': 'red', 'Neutral': 'blue', 'Positive': 'green'}
    colors = [colors_map.get(label, 'purple') for label in error_counts.index]
    ax5.bar(range(len(error_counts)), error_counts.values, color=colors, edgecolor='black', alpha=0.7)
    ax5.set_xticks(range(len(error_counts)))
    ax5.set_xticklabels(error_counts.index, rotation=45)
    ax5.set_title('Error Count by True Class', fontsize=12, fontweight='bold')
    ax5.set_ylabel('Number of Errors', fontsize=10)
    ax5.grid(axis='y', alpha=0.3)
    for i, v in enumerate(error_counts.values):
        ax5.text(i, v + 50, str(v), ha='center', fontweight='bold')
    
    # 6. Errors by Predicted Class
    ax6 = plt.subplot(2, 3, 6)
    pred_counts = errors_df['predicted_label'].value_counts()
    colors = [colors_map.get(label, 'purple') for label in pred_counts.index]
    ax6.bar(range(len(pred_counts)), pred_counts.values, color=colors, edgecolor='black', alpha=0.7)
    ax6.set_xticks(range(len(pred_counts)))
    ax6.set_xticklabels(pred_counts.index, rotation=45)
    ax6.set_title('Error Count by Predicted Class', fontsize=12, fontweight='bold')
    ax6.set_ylabel('Number of Errors', fontsize=10)
    ax6.grid(axis='y', alpha=0.3)
    for i, v in enumerate(pred_counts.values):
        ax6.text(i, v + 50, str(v), ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('error_analysis_visualizations.png', dpi=300, bbox_inches='tight')
    print("\n   ✓ Saved: error_analysis_visualizations.png")
    plt.close()

def save_error_report(errors_df, sample_errors):
    """Save detailed error report to file"""
    print("\n   Saving detailed error report...")
    
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    with open('error_analysis_report.txt', 'w', encoding='utf-8') as f:
        f.write("="*100 + "\n")
        f.write("DETAILED ERROR ANALYSIS REPORT\n")
        f.write("="*100 + "\n\n")
        f.write(f"Generated: {timestamp}\n")
        f.write(f"Total Errors Analyzed: {len(errors_df):,}\n\n")
        
        f.write("-"*100 + "\n")
        f.write("SUMMARY STATISTICS\n")
        f.write("-"*100 + "\n")
        f.write(f"Average Confidence on Errors: {errors_df['confidence'].mean():.4f}\n")
        f.write(f"Median Confidence on Errors: {errors_df['confidence'].median():.4f}\n")
        f.write(f"Average Text Length: {errors_df['text_length'].mean():.1f} characters\n")
        f.write(f"Average Word Count: {errors_df['word_count'].mean():.1f} words\n\n")
        
        f.write("-"*100 + "\n")
        f.write("DETAILED ERROR EXAMPLES\n")
        f.write("-"*100 + "\n\n")
        
        for idx, (_, row) in enumerate(sample_errors.iterrows(), 1):
            f.write(f"\nERROR #{idx}\n")
            f.write("-"*100 + "\n")
            f.write(f"Text: \"{row['text']}\"\n\n")
            f.write(f"True Label: {row['true_label']}\n")
            f.write(f"Predicted: {row['predicted_label']}\n")
            f.write(f"Confidence: {row['confidence']:.2%}\n\n")
            
            # Probability scores
            f.write("Probability Scores:\n")
            prob_cols = [col for col in row.index if col.startswith('prob_')]
            probs = [(col.replace('prob_', ''), row[col]) for col in prob_cols]
            probs_sorted = sorted(probs, key=lambda x: x[1], reverse=True)
            for class_name, prob in probs_sorted:
                f.write(f"  {class_name:12s}: {prob:6.2%}\n")
            
            f.write("\n" + "="*100 + "\n")
    
    print("   ✓ Saved: error_analysis_report.txt")
    
    # Also save errors to CSV for further analysis
    errors_df.to_csv('misclassified_examples.csv', index=False, encoding='utf-8')
    print("   ✓ Saved: misclassified_examples.csv (all errors)")

def main():
    """Main execution"""
    # Load model and data
    model, vectorizer, df = load_model_and_data()
    
    # Prepare data and make predictions
    X_test, y_test, y_pred, y_pred_proba, classes = prepare_data_and_predict(model, vectorizer, df)
    
    # Find misclassifications
    errors_df, results_df = find_misclassifications(X_test, y_test, y_pred, y_pred_proba, classes)
    
    # Analyze error patterns
    error_cm = analyze_error_patterns(errors_df, classes)
    
    # Display detailed errors (at least 10)
    sample_errors = display_detailed_errors(errors_df, num_samples=15)  # Showing 15 for good measure
    
    # Create visualizations
    create_error_visualizations(errors_df, error_cm, classes)
    
    # Save report
    save_error_report(errors_df, sample_errors)
    
    print("\n" + "="*100)
    print("✅ ERROR ANALYSIS COMPLETED!")
    print("="*100)
    print("\nGenerated Files:")
    print("  1. error_analysis_visualizations.png - Visual analysis of error patterns")
    print("  2. error_analysis_report.txt - Detailed text report of errors")
    print("  3. misclassified_examples.csv - All misclassified examples for further analysis")
    print("\n" + "="*100)

if __name__ == "__main__":
    main()

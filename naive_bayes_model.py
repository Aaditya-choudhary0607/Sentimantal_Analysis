"""
Naive Bayes Model for Sentiment Analysis
This script creates a Naive Bayes classifier for sentiment analysis using the preprocessed Twitter dataset.
Train-Test Split: 70:30
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    accuracy_score,
    precision_recall_fscore_support
)
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from datetime import datetime

# Set random seed for reproducibility
RANDOM_STATE = 42

def load_data(filepath):
    """Load the preprocessed dataset"""
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    print(f"Dataset shape: {df.shape}")
    print(f"\nSentiment distribution:\n{df['sentiment'].value_counts()}")
    return df

def prepare_features(df):
    """Prepare features and target variable"""
    print("\nPreparing features...")
    
    # Use text as the main feature
    X = df['text'].fillna('')  # Handle any missing values
    y = df['sentiment']
    
    print(f"Number of samples: {len(X)}")
    print(f"Number of unique sentiments: {y.nunique()}")
    
    return X, y

def create_train_test_split(X, y, test_size=0.3):
    """Split data into training and testing sets (70:30)"""
    print(f"\nSplitting data into train (70%) and test (30%) sets...")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=RANDOM_STATE,
        stratify=y  # Maintain class distribution
    )
    
    print(f"Training set size: {len(X_train)} ({len(X_train)/len(X)*100:.1f}%)")
    print(f"Testing set size: {len(X_test)} ({len(X_test)/len(X)*100:.1f}%)")
    print(f"\nTraining set sentiment distribution:\n{pd.Series(y_train).value_counts()}")
    print(f"\nTesting set sentiment distribution:\n{pd.Series(y_test).value_counts()}")
    
    return X_train, X_test, y_train, y_test

def vectorize_text(X_train, X_test):
    """Convert text to TF-IDF features"""
    print("\nVectorizing text using TF-IDF...")
    
    # Create TF-IDF vectorizer
    vectorizer = TfidfVectorizer(
        max_features=5000,  # Limit to top 5000 features
        min_df=2,           # Ignore terms that appear in less than 2 documents
        max_df=0.8,         # Ignore terms that appear in more than 80% of documents
        ngram_range=(1, 2), # Use unigrams and bigrams
        strip_accents='unicode',
        lowercase=True
    )
    
    # Fit on training data and transform both train and test
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    print(f"TF-IDF matrix shape (train): {X_train_tfidf.shape}")
    print(f"TF-IDF matrix shape (test): {X_test_tfidf.shape}")
    print(f"Number of features: {len(vectorizer.get_feature_names_out())}")
    
    return X_train_tfidf, X_test_tfidf, vectorizer

def train_naive_bayes(X_train_tfidf, y_train):
    """Train Multinomial Naive Bayes classifier"""
    print("\nTraining Naive Bayes model...")
    
    # Create and train the model
    nb_model = MultinomialNB(alpha=1.0)  # Laplace smoothing
    nb_model.fit(X_train_tfidf, y_train)
    
    print("Model training completed!")
    
    return nb_model

def evaluate_model(model, X_train_tfidf, X_test_tfidf, y_train, y_test):
    """Evaluate the model performance"""
    print("\n" + "="*60)
    print("MODEL EVALUATION")
    print("="*60)
    
    # Training accuracy
    train_predictions = model.predict(X_train_tfidf)
    train_accuracy = accuracy_score(y_train, train_predictions)
    print(f"\nTraining Accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
    
    # Testing accuracy
    test_predictions = model.predict(X_test_tfidf)
    test_accuracy = accuracy_score(y_test, test_predictions)
    print(f"Testing Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    
    # Detailed classification report
    print("\n" + "-"*60)
    print("CLASSIFICATION REPORT (Test Set)")
    print("-"*60)
    print(classification_report(y_test, test_predictions))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, test_predictions)
    
    return test_predictions, cm, train_accuracy, test_accuracy

def plot_confusion_matrix(cm, classes, save_path='confusion_matrix.png'):
    """Plot and save confusion matrix"""
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    plt.title('Confusion Matrix - Naive Bayes Sentiment Analysis', fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nConfusion matrix saved to: {save_path}")
    plt.close()

def plot_sentiment_distribution(y_train, y_test, save_path='sentiment_distribution_split.png'):
    """Plot sentiment distribution in train and test sets"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Training set
    train_counts = pd.Series(y_train).value_counts().sort_index()
    axes[0].bar(train_counts.index, train_counts.values, color='skyblue', edgecolor='black')
    axes[0].set_title('Training Set Sentiment Distribution (70%)', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Sentiment', fontsize=12)
    axes[0].set_ylabel('Count', fontsize=12)
    axes[0].grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for i, v in enumerate(train_counts.values):
        axes[0].text(i, v + 50, str(v), ha='center', va='bottom', fontweight='bold')
    
    # Testing set
    test_counts = pd.Series(y_test).value_counts().sort_index()
    axes[1].bar(test_counts.index, test_counts.values, color='lightcoral', edgecolor='black')
    axes[1].set_title('Testing Set Sentiment Distribution (30%)', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Sentiment', fontsize=12)
    axes[1].set_ylabel('Count', fontsize=12)
    axes[1].grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for i, v in enumerate(test_counts.values):
        axes[1].text(i, v + 20, str(v), ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Sentiment distribution plot saved to: {save_path}")
    plt.close()

def save_model(model, vectorizer, filepath='naive_bayes_model.pkl'):
    """Save the trained model and vectorizer"""
    model_data = {
        'model': model,
        'vectorizer': vectorizer,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    
    with open(filepath, 'wb') as f:
        pickle.dump(model_data, f)
    
    print(f"\nModel and vectorizer saved to: {filepath}")

def save_results_report(train_acc, test_acc, y_test, predictions, filepath='model_results.txt'):
    """Save detailed results to a text file"""
    with open(filepath, 'w') as f:
        f.write("="*60 + "\n")
        f.write("NAIVE BAYES SENTIMENT ANALYSIS - MODEL RESULTS\n")
        f.write("="*60 + "\n\n")
        
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Train-Test Split: 70:30\n")
        f.write(f"Random State: {RANDOM_STATE}\n\n")
        
        f.write("-"*60 + "\n")
        f.write("ACCURACY METRICS\n")
        f.write("-"*60 + "\n")
        f.write(f"Training Accuracy: {train_acc:.4f} ({train_acc*100:.2f}%)\n")
        f.write(f"Testing Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)\n\n")
        
        f.write("-"*60 + "\n")
        f.write("CLASSIFICATION REPORT\n")
        f.write("-"*60 + "\n")
        f.write(classification_report(y_test, predictions))
        
        f.write("\n" + "-"*60 + "\n")
        f.write("CONFUSION MATRIX\n")
        f.write("-"*60 + "\n")
        cm = confusion_matrix(y_test, predictions)
        f.write(str(cm))
    
    print(f"Results report saved to: {filepath}")

def main():
    """Main execution function"""
    print("="*60)
    print("NAIVE BAYES SENTIMENT ANALYSIS MODEL")
    print("Train-Test Split: 70:30")
    print("="*60)
    
    # Load data
    df = load_data('twitter_training_with_features.csv')
    
    # Prepare features
    X, y = prepare_features(df)
    
    # Create train-test split (70:30)
    X_train, X_test, y_train, y_test = create_train_test_split(X, y, test_size=0.3)
    
    # Plot sentiment distribution
    plot_sentiment_distribution(y_train, y_test)
    
    # Vectorize text
    X_train_tfidf, X_test_tfidf, vectorizer = vectorize_text(X_train, X_test)
    
    # Train model
    nb_model = train_naive_bayes(X_train_tfidf, y_train)
    
    # Evaluate model
    predictions, cm, train_acc, test_acc = evaluate_model(
        nb_model, X_train_tfidf, X_test_tfidf, y_train, y_test
    )
    
    # Plot confusion matrix
    classes = sorted(y.unique())
    plot_confusion_matrix(cm, classes)
    
    # Save model
    save_model(nb_model, vectorizer)
    
    # Save results report
    save_results_report(train_acc, test_acc, y_test, predictions)
    
    print("\n" + "="*60)
    print("MODEL TRAINING AND EVALUATION COMPLETED SUCCESSFULLY!")
    print("="*60)
    print("\nGenerated files:")
    print("  1. naive_bayes_model.pkl - Trained model and vectorizer")
    print("  2. confusion_matrix.png - Confusion matrix visualization")
    print("  3. sentiment_distribution_split.png - Train/test distribution")
    print("  4. model_results.txt - Detailed results report")

if __name__ == "__main__":
    main()

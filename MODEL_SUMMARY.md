# Naive Bayes Sentiment Analysis Model - Summary

## Overview
This document summarizes the Naive Bayes machine learning model created for sentiment analysis on the Twitter dataset.

## Model Specifications

### Dataset
- **Source**: `twitter_training_with_features.csv`
- **Total Samples**: 74,683 tweets
- **Features**: Text data with engineered features
- **Target Variable**: Sentiment (4 classes: Positive, Negative, Neutral, Irrelevant)

### Train-Test Split
- **Training Set**: 70% (52,278 samples)
- **Testing Set**: 30% (22,405 samples)
- **Split Method**: Stratified split to maintain class distribution
- **Random State**: 42 (for reproducibility)

### Model Configuration
- **Algorithm**: Multinomial Naive Bayes
- **Text Vectorization**: TF-IDF (Term Frequency-Inverse Document Frequency)
  - Max Features: 5,000
  - N-gram Range: (1, 2) - Unigrams and Bigrams
  - Min Document Frequency: 2
  - Max Document Frequency: 0.8
- **Smoothing**: Laplace smoothing (alpha=1.0)

## Model Performance

### Accuracy Metrics
- **Training Accuracy**: 64.49%
- **Testing Accuracy**: 62.00%

The model shows good generalization with only a 2.49% difference between training and testing accuracy, indicating no significant overfitting.

### Classification Report (Test Set)

| Sentiment  | Precision | Recall | F1-Score | Support |
|------------|-----------|--------|----------|---------|
| Irrelevant | 0.71      | 0.30   | 0.42     | 3,897   |
| Negative   | 0.60      | 0.81   | 0.69     | 6,763   |
| Neutral    | 0.64      | 0.51   | 0.57     | 5,495   |
| Positive   | 0.61      | 0.71   | 0.66     | 6,250   |
| **Overall**| **0.63**  | **0.62**| **0.60**| **22,405** |

### Key Insights

1. **Best Performance**: The model performs best on **Negative** sentiment
   - Highest recall (81%) - good at identifying negative tweets
   - F1-score of 0.69

2. **Challenging Class**: **Irrelevant** tweets are the most difficult
   - Low recall (30%) - many irrelevant tweets are misclassified
   - This is common as irrelevant content can be ambiguous

3. **Balanced Performance**: Positive and Neutral sentiments show moderate performance
   - Both achieve F1-scores around 0.57-0.66

### Confusion Matrix Analysis

The confusion matrix shows:
- **Negative tweets** are well-identified (5,452 out of 6,763 correctly classified)
- **Positive tweets** are also well-identified (4,459 out of 6,250 correctly classified)
- **Irrelevant tweets** are often confused with other classes (only 1,164 out of 3,897 correctly classified)
- **Neutral tweets** show moderate performance (2,817 out of 5,495 correctly classified)

## Generated Files

1. **naive_bayes_model.pkl** (486 KB)
   - Trained Naive Bayes model
   - TF-IDF vectorizer
   - Can be loaded for making predictions on new data

2. **confusion_matrix.png** (167 KB)
   - Visual representation of model predictions vs actual labels
   - Helps identify which classes are confused with each other

3. **sentiment_distribution_split.png** (167 KB)
   - Shows the distribution of sentiments in training and testing sets
   - Confirms stratified split maintained class proportions

4. **model_results.txt** (1.3 KB)
   - Detailed text report of all metrics
   - Includes accuracy, precision, recall, F1-scores, and confusion matrix

## How to Use the Model

### Loading the Model
```python
import pickle

# Load the saved model
with open('naive_bayes_model.pkl', 'rb') as f:
    model_data = pickle.load(f)

model = model_data['model']
vectorizer = model_data['vectorizer']
```

### Making Predictions
```python
# New tweets to classify
new_tweets = [
    "I love this game! It's amazing!",
    "This is terrible, worst experience ever",
    "The weather is nice today"
]

# Vectorize the new tweets
new_tweets_tfidf = vectorizer.transform(new_tweets)

# Make predictions
predictions = model.predict(new_tweets_tfidf)
probabilities = model.predict_proba(new_tweets_tfidf)

print("Predictions:", predictions)
print("Probabilities:", probabilities)
```

## Strengths and Limitations

### Strengths
✅ Fast training and prediction
✅ Good performance on Negative sentiment detection
✅ No overfitting (similar train/test accuracy)
✅ Works well with TF-IDF features
✅ Interpretable results

### Limitations
❌ Moderate overall accuracy (62%)
❌ Struggles with Irrelevant class
❌ Assumes feature independence (Naive Bayes assumption)
❌ May not capture complex linguistic patterns

## Recommendations for Improvement

1. **Feature Engineering**
   - Add sentiment lexicon features
   - Include emoji sentiment scores
   - Use word embeddings (Word2Vec, GloVe)

2. **Model Enhancements**
   - Try ensemble methods (Random Forest, Gradient Boosting)
   - Experiment with deep learning (LSTM, BERT)
   - Tune hyperparameters (alpha, max_features, ngram_range)

3. **Data Preprocessing**
   - Better handling of irrelevant tweets
   - More aggressive text cleaning
   - Balance class distribution using SMOTE

4. **Class-Specific Strategies**
   - Consider binary classification (Positive vs Negative only)
   - Use hierarchical classification
   - Apply cost-sensitive learning for imbalanced classes

## Conclusion

The Naive Bayes model achieves a **62% accuracy** on the test set with a **70:30 train-test split**. While this is a solid baseline, there is room for improvement, especially for the Irrelevant class. The model is particularly good at detecting Negative sentiment (81% recall) and provides a fast, interpretable solution for sentiment analysis.

---
**Model Created**: December 23, 2025
**Framework**: scikit-learn
**Python Version**: 3.x

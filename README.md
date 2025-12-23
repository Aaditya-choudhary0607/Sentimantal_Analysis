# Naive Bayes Sentiment Analysis Model

## 📊 Project Overview

This project implements a **Naive Bayes machine learning model** for sentiment analysis on Twitter data. The model classifies tweets into four sentiment categories: **Positive**, **Negative**, **Neutral**, and **Irrelevant**.

### Key Features
- ✅ **70:30 Train-Test Split** for robust evaluation
- ✅ **TF-IDF Vectorization** for text feature extraction
- ✅ **Multinomial Naive Bayes** classifier
- ✅ **62% Testing Accuracy** with good generalization
- ✅ **Comprehensive Evaluation Metrics** and visualizations
- ✅ **Ready-to-use Prediction Script**

---

## 📁 Project Structure

```
sentimental analysis/
│
├── naive_bayes_model.py              # Main training script
├── predict_sentiment.py              # Prediction demo script
├── MODEL_SUMMARY.md                  # Detailed model documentation
│
├── naive_bayes_model.pkl             # Trained model (486 KB)
├── model_results.txt                 # Performance metrics
├── confusion_matrix.png              # Confusion matrix visualization
├── sentiment_distribution_split.png  # Train/test distribution
│
└── twitter_training_with_features.csv # Dataset with features
```

---

## 🚀 Quick Start

### 1. Train the Model

```bash
python naive_bayes_model.py
```

This will:
- Load the preprocessed Twitter dataset
- Split data into 70% training and 30% testing
- Train a Naive Bayes classifier
- Generate evaluation metrics and visualizations
- Save the trained model

### 2. Make Predictions

```bash
python predict_sentiment.py
```

This demonstrates how to:
- Load the trained model
- Predict sentiment for new tweets
- Display confidence scores for each class

---

## 📈 Model Performance

### Overall Accuracy
- **Training Accuracy**: 64.49%
- **Testing Accuracy**: 62.00%

### Per-Class Performance (Test Set)

| Sentiment  | Precision | Recall | F1-Score | Support |
|------------|-----------|--------|----------|---------|
| Irrelevant | 0.71      | 0.30   | 0.42     | 3,897   |
| Negative   | 0.60      | 0.81   | 0.69     | 6,763   |
| Neutral    | 0.64      | 0.51   | 0.57     | 5,495   |
| Positive   | 0.61      | 0.71   | 0.66     | 6,250   |

### Key Insights
- 🎯 **Best at detecting Negative sentiment** (81% recall)
- 📊 **Good balance** between Positive and Negative classes
- ⚠️ **Challenges with Irrelevant tweets** (30% recall)
- ✅ **No overfitting** (similar train/test accuracy)

---

## 💻 Usage Examples

### Load and Use the Model

```python
import pickle

# Load the model
with open('naive_bayes_model.pkl', 'rb') as f:
    model_data = pickle.load(f)

model = model_data['model']
vectorizer = model_data['vectorizer']

# Predict sentiment
new_tweets = ["I love this!", "This is terrible"]
tweets_tfidf = vectorizer.transform(new_tweets)
predictions = model.predict(tweets_tfidf)
probabilities = model.predict_proba(tweets_tfidf)

print("Predictions:", predictions)
print("Probabilities:", probabilities)
```

### Example Output

```
Text: "I absolutely love this game! Best experience ever!"
Predicted Sentiment: Positive
Confidence Scores:
  Positive    : 0.7234 (72.34%) ████████████████████████████████████
  Neutral     : 0.1456 (14.56%) ███████
  Negative    : 0.0892 (8.92%)  ████
  Irrelevant  : 0.0418 (4.18%)  ██
```

---

## 🔧 Technical Details

### Model Configuration

**Algorithm**: Multinomial Naive Bayes
- Laplace smoothing (alpha=1.0)
- Suitable for text classification with discrete features

**Text Vectorization**: TF-IDF
- Max features: 5,000
- N-grams: Unigrams and Bigrams (1, 2)
- Min document frequency: 2
- Max document frequency: 0.8

**Data Split**:
- Training: 70% (52,278 samples)
- Testing: 30% (22,405 samples)
- Stratified split to maintain class distribution

### Dataset Information

- **Total Samples**: 74,683 tweets
- **Features**: Text data with engineered features
- **Classes**: 4 (Positive, Negative, Neutral, Irrelevant)
- **Source**: Twitter sentiment dataset

---

## 📊 Visualizations

### 1. Confusion Matrix
![Confusion Matrix](confusion_matrix.png)

Shows the model's prediction accuracy for each class and common misclassifications.

### 2. Sentiment Distribution
![Sentiment Distribution](sentiment_distribution_split.png)

Displays the distribution of sentiments in training and testing sets.

---

## 🎯 Model Strengths

✅ **Fast Training & Prediction**: Naive Bayes is computationally efficient  
✅ **Good Generalization**: Minimal overfitting (2.5% gap)  
✅ **Interpretable**: Easy to understand feature importance  
✅ **Robust to Noise**: Works well with TF-IDF features  
✅ **Scalable**: Can handle large datasets efficiently  

---

## ⚠️ Limitations

❌ **Moderate Accuracy**: 62% leaves room for improvement  
❌ **Independence Assumption**: Assumes features are independent  
❌ **Struggles with Irrelevant Class**: Low recall (30%)  
❌ **Context Limitations**: May miss sarcasm and complex patterns  

---

## 🔮 Future Improvements

### 1. Advanced Models
- Try **ensemble methods** (Random Forest, XGBoost)
- Experiment with **deep learning** (LSTM, BERT, Transformers)
- Use **pre-trained embeddings** (Word2Vec, GloVe, FastText)

### 2. Feature Engineering
- Add **sentiment lexicons** (VADER, TextBlob)
- Include **emoji sentiment scores**
- Extract **linguistic features** (POS tags, dependency parsing)

### 3. Data Preprocessing
- Better **handling of irrelevant tweets**
- More **aggressive text cleaning**
- **Balance classes** using SMOTE or oversampling

### 4. Hyperparameter Tuning
- Grid search for optimal `alpha` value
- Experiment with different `max_features` and `ngram_range`
- Try different vectorization techniques (Count Vectorizer, Hash Vectorizer)

---

## 📚 Dependencies

```
pandas
numpy
scikit-learn
matplotlib
seaborn
pickle
```

Install all dependencies:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

---

## 📝 Files Generated

| File | Description | Size |
|------|-------------|------|
| `naive_bayes_model.pkl` | Trained model + vectorizer | 486 KB |
| `model_results.txt` | Detailed metrics report | 1.3 KB |
| `confusion_matrix.png` | Confusion matrix plot | 167 KB |
| `sentiment_distribution_split.png` | Train/test distribution | 167 KB |

---

## 🤝 Contributing

Suggestions for improvement:
1. Implement cross-validation
2. Add more evaluation metrics (ROC-AUC, PR curves)
3. Create a web interface for predictions
4. Add support for multilingual sentiment analysis
5. Implement real-time Twitter sentiment tracking

---

## 📄 License

This project is for educational purposes.

---

## 👨‍💻 Author

Created as part of a sentiment analysis machine learning project.

**Date**: December 23, 2025  
**Framework**: scikit-learn  
**Language**: Python 3.x

---

## 📞 Support

For questions or issues:
1. Check `MODEL_SUMMARY.md` for detailed documentation
2. Review `model_results.txt` for performance metrics
3. Run `predict_sentiment.py` for usage examples

---

**Happy Sentiment Analysis! 🎉**

"""
Example script to use the trained Naive Bayes model for sentiment prediction
"""

import pickle
import pandas as pd

def load_model(model_path='naive_bayes_model.pkl'):
    """Load the trained model and vectorizer"""
    print("Loading trained model...")
    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)
    
    print(f"Model loaded successfully!")
    print(f"Model trained on: {model_data['timestamp']}")
    
    return model_data['model'], model_data['vectorizer']

def predict_sentiment(texts, model, vectorizer):
    """Predict sentiment for given texts"""
    # Vectorize the input texts
    texts_tfidf = vectorizer.transform(texts)
    
    # Make predictions
    predictions = model.predict(texts_tfidf)
    probabilities = model.predict_proba(texts_tfidf)
    
    # Get class names
    classes = model.classes_
    
    return predictions, probabilities, classes

def display_predictions(texts, predictions, probabilities, classes):
    """Display predictions in a readable format"""
    print("\n" + "="*80)
    print("SENTIMENT PREDICTIONS")
    print("="*80)
    
    for i, text in enumerate(texts):
        print(f"\nText {i+1}: \"{text}\"")
        print(f"Predicted Sentiment: {predictions[i]}")
        print(f"Confidence Scores:")
        
        # Sort probabilities in descending order
        prob_dict = {classes[j]: probabilities[i][j] for j in range(len(classes))}
        sorted_probs = sorted(prob_dict.items(), key=lambda x: x[1], reverse=True)
        
        for sentiment, prob in sorted_probs:
            bar = "█" * int(prob * 50)
            print(f"  {sentiment:12s}: {prob:.4f} ({prob*100:5.2f}%) {bar}")
        print("-" * 80)

def main():
    """Main execution function"""
    # Load the trained model
    model, vectorizer = load_model()
    
    # Example tweets to classify
    example_tweets = [
        "I absolutely love this game! Best experience ever!",
        "This is terrible. Worst product I've ever bought.",
        "The weather is nice today.",
        "Just had lunch.",
        "I'm so excited for the new update! Can't wait!",
        "Disappointed with the service. Not recommended.",
        "It's okay, nothing special.",
        "Check out this link for more information.",
        "Feeling happy and grateful today!",
        "This doesn't work at all. Very frustrating."
    ]
    
    print("\n" + "="*80)
    print("NAIVE BAYES SENTIMENT ANALYSIS - PREDICTION DEMO")
    print("="*80)
    print(f"\nAnalyzing {len(example_tweets)} sample tweets...")
    
    # Make predictions
    predictions, probabilities, classes = predict_sentiment(example_tweets, model, vectorizer)
    
    # Display results
    display_predictions(example_tweets, predictions, probabilities, classes)
    
    # Summary statistics
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    pred_counts = pd.Series(predictions).value_counts()
    print("\nSentiment Distribution:")
    for sentiment, count in pred_counts.items():
        print(f"  {sentiment:12s}: {count} ({count/len(predictions)*100:.1f}%)")

if __name__ == "__main__":
    main()

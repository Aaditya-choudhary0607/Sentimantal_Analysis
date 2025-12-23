import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import string

# Download required NLTK data
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

class TwitterPreprocessor:
    """Preprocessor for Twitter sentiment analysis data"""
    
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        # Keep sentiment-related stopwords
        self.stop_words = set(stopwords.words('english')) - {
            'not', 'no', 'nor', 'neither', 'never', 'none', 'nothing',
            'but', 'however', 'although', 'yet', 'very', 'too', 'more', 'most'
        }
    
    def clean_text(self, text):
        """Clean and normalize tweet text"""
        if pd.isna(text):
            return ""
        
        # Convert to string and lowercase
        text = str(text).lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove mentions (@username)
        text = re.sub(r'@\w+', '', text)
        
        # Remove hashtags (keep the text, remove #)
        text = re.sub(r'#(\w+)', r'\1', text)
        
        # Remove special characters and numbers
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def tokenize_and_lemmatize(self, text):
        """Tokenize, remove stopwords, and lemmatize"""
        if not text:
            return ""
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords and lemmatize
        tokens = [
            self.lemmatizer.lemmatize(token) 
            for token in tokens 
            if token not in self.stop_words and len(token) > 2
        ]
        
        return ' '.join(tokens)
    
    def engineer_features(self, df):
        """Create additional features from text"""
        df['tweet_length'] = df['cleaned_text'].apply(len)
        df['word_count'] = df['cleaned_text'].apply(lambda x: len(x.split()))
        df['avg_word_length'] = df.apply(
            lambda row: row['tweet_length'] / row['word_count'] if row['word_count'] > 0 else 0,
            axis=1
        )
        return df
    
    def encode_sentiment(self, sentiment):
        """Encode sentiment labels to numeric values"""
        sentiment_map = {
            'Positive': 2,
            'Neutral': 1,
            'Negative': 0,
            'Irrelevant': -1  # If present in data
        }
        return sentiment_map.get(sentiment, 1)  # Default to Neutral if unknown
    
    def preprocess_dataset(self, input_file, output_file):
        """Complete preprocessing pipeline"""
        print(f"Loading data from {input_file}...")
        # Load CSV without header, assign column names
        df = pd.read_csv(input_file, header=None, names=['id', 'topic', 'sentiment', 'text'])
        
        print(f"Original dataset shape: {df.shape}")
        print(f"Columns: {df.columns.tolist()}")
        
        # Use the 'text' and 'sentiment' columns directly
        print(f"Using text column: 'text', sentiment column: 'sentiment'")

        
        # Remove duplicates
        print("Removing duplicates...")
        df = df.drop_duplicates(subset=['text'], keep='first')
        
        # Handle missing values
        print("Handling missing values...")
        df = df.dropna(subset=['text', 'sentiment'])
        
        # Clean text
        print("Cleaning text...")
        df['cleaned_text'] = df['text'].apply(self.clean_text)
        
        # Filter short tweets (less than 3 words)
        print("Filtering short tweets...")
        df = df[df['cleaned_text'].str.split().str.len() >= 3]
        
        # Tokenize and lemmatize
        print("Tokenizing and lemmatizing...")
        df['processed_text'] = df['cleaned_text'].apply(self.tokenize_and_lemmatize)
        
        # Remove empty processed texts
        df = df[df['processed_text'].str.len() > 0]
        
        # Engineer features
        print("Engineering features...")
        df = self.engineer_features(df)
        
        # Encode sentiment
        print("Encoding sentiment labels...")
        df['sentiment_encoded'] = df['sentiment'].apply(self.encode_sentiment)
        
        # Reorder columns
        columns_order = [
            'text', 'cleaned_text', 'processed_text', 
            'sentiment', 'sentiment_encoded',
            'tweet_length', 'word_count', 'avg_word_length'
        ]
        df = df[columns_order]
        
        # Save preprocessed data
        print(f"Saving preprocessed data to {output_file}...")
        df.to_csv(output_file, index=False)
        
        # Generate report
        self.generate_report(df, output_file)
        
        return df
    
    def generate_report(self, df, output_file):
        """Generate preprocessing report"""
        print("\n" + "="*60)
        print("PREPROCESSING REPORT")
        print("="*60)
        print(f"Final dataset shape: {df.shape}")
        print(f"\nSentiment distribution:")
        print(df['sentiment'].value_counts())
        print(f"\nSentiment encoding:")
        print(df.groupby('sentiment')['sentiment_encoded'].first())
        print(f"\nFeature statistics:")
        print(df[['tweet_length', 'word_count', 'avg_word_length']].describe())
        print(f"\nSample preprocessed tweets:")
        print(df[['text', 'processed_text', 'sentiment']].head(3).to_string())
        print(f"\nData saved to: {output_file}")
        print("="*60)


def main():
    """Main execution function"""
    preprocessor = TwitterPreprocessor()
    
    # Preprocess training data
    print("\n### PREPROCESSING TRAINING DATA ###\n")
    train_df = preprocessor.preprocess_dataset(
        input_file='New folder/twitter_training.csv',
        output_file='twitter_training_preprocessed.csv'
    )
    
    # Preprocess validation data
    print("\n\n### PREPROCESSING VALIDATION DATA ###\n")
    val_df = preprocessor.preprocess_dataset(
        input_file='New folder/twitter_validation.csv',
        output_file='twitter_validation_preprocessed.csv'
    )
    
    print("\n✓ Preprocessing complete!")


if __name__ == "__main__":
    main()

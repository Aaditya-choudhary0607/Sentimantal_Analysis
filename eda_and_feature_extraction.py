"""
Twitter Sentiment Analysis - EDA and Feature Extraction
========================================================
This script performs exploratory data analysis and extracts features
from the Twitter sentiment datasets.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

# File paths
TRAIN_FILE = r"C:\Users\aaditya\Desktop\sentimental analysis\twitter_training.csv"
VALIDATION_FILE = r"C:\Users\aaditya\Desktop\sentimental analysis\twitter_validation.csv"

print("=" * 80)
print("TWITTER SENTIMENT ANALYSIS - EDA & FEATURE EXTRACTION")
print("=" * 80)

# ============================================================================
# 1. LOAD DATA
# ============================================================================
print("\n[1/7] Loading datasets...")

# Load datasets (no header in the CSV files)
train_df = pd.read_csv(TRAIN_FILE, header=None, names=['id', 'topic', 'sentiment', 'text'])
val_df = pd.read_csv(VALIDATION_FILE, header=None, names=['id', 'topic', 'sentiment', 'text'])

print(f"✓ Training data loaded: {train_df.shape[0]:,} rows, {train_df.shape[1]} columns")
print(f"✓ Validation data loaded: {val_df.shape[0]:,} rows, {val_df.shape[1]} columns")

# ============================================================================
# 2. BASIC DATA EXPLORATION
# ============================================================================
print("\n[2/7] Performing basic data exploration...")

print("\n--- Training Data Info ---")
print(train_df.info())
print("\n--- First 5 rows ---")
print(train_df.head())

print("\n--- Missing Values ---")
print(f"Training: \n{train_df.isnull().sum()}")
print(f"\nValidation: \n{val_df.isnull().sum()}")

print("\n--- Data Types ---")
print(train_df.dtypes)

# ============================================================================
# 3. SENTIMENT DISTRIBUTION ANALYSIS
# ============================================================================
print("\n[3/7] Analyzing sentiment distribution...")

# Sentiment counts
train_sentiment_counts = train_df['sentiment'].value_counts()
val_sentiment_counts = val_df['sentiment'].value_counts()

print("\n--- Training Set Sentiment Distribution ---")
print(train_sentiment_counts)
print(f"\nPercentages:")
print(train_sentiment_counts / len(train_df) * 100)

print("\n--- Validation Set Sentiment Distribution ---")
print(val_sentiment_counts)
print(f"\nPercentages:")
print(val_sentiment_counts / len(val_df) * 100)

# Visualize sentiment distribution
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Training set
train_sentiment_counts.plot(kind='bar', ax=axes[0], color='skyblue', edgecolor='black')
axes[0].set_title('Training Set - Sentiment Distribution', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Sentiment', fontsize=12)
axes[0].set_ylabel('Count', fontsize=12)
axes[0].tick_params(axis='x', rotation=45)
for i, v in enumerate(train_sentiment_counts):
    axes[0].text(i, v + 500, str(v), ha='center', fontweight='bold')

# Validation set
val_sentiment_counts.plot(kind='bar', ax=axes[1], color='lightcoral', edgecolor='black')
axes[1].set_title('Validation Set - Sentiment Distribution', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Sentiment', fontsize=12)
axes[1].set_ylabel('Count', fontsize=12)
axes[1].tick_params(axis='x', rotation=45)
for i, v in enumerate(val_sentiment_counts):
    axes[1].text(i, v + 20, str(v), ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig(r"C:\Users\aaditya\Desktop\sentimental analysis\sentiment_distribution.png", dpi=300, bbox_inches='tight')
print("✓ Sentiment distribution plot saved")
plt.close()

# ============================================================================
# 4. TOPIC ANALYSIS
# ============================================================================
print("\n[4/7] Analyzing topics...")

# Top topics
train_topic_counts = train_df['topic'].value_counts().head(15)
print("\n--- Top 15 Topics in Training Set ---")
print(train_topic_counts)

# Visualize top topics
plt.figure(figsize=(12, 6))
train_topic_counts.plot(kind='barh', color='teal', edgecolor='black')
plt.title('Top 15 Topics in Training Set', fontsize=14, fontweight='bold')
plt.xlabel('Count', fontsize=12)
plt.ylabel('Topic', fontsize=12)
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(r"C:\Users\aaditya\Desktop\sentimental analysis\top_topics.png", dpi=300, bbox_inches='tight')
print("✓ Top topics plot saved")
plt.close()

# ============================================================================
# 5. TEXT FEATURE EXTRACTION
# ============================================================================
print("\n[5/7] Extracting text features...")

def extract_text_features(df):
    """Extract various features from tweet text"""
    
    # Create a copy to avoid modifying original
    df = df.copy()
    
    # Basic text features
    df['text_length'] = df['text'].astype(str).apply(len)
    df['word_count'] = df['text'].astype(str).apply(lambda x: len(x.split()))
    df['avg_word_length'] = df['text'].astype(str).apply(
        lambda x: np.mean([len(word) for word in x.split()]) if len(x.split()) > 0 else 0
    )
    
    # Special character counts
    df['char_count'] = df['text'].astype(str).apply(lambda x: len(x.replace(' ', '')))
    df['punctuation_count'] = df['text'].astype(str).apply(
        lambda x: len([c for c in x if c in '!\"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~'])
    )
    df['uppercase_count'] = df['text'].astype(str).apply(lambda x: len([c for c in x if c.isupper()]))
    df['lowercase_count'] = df['text'].astype(str).apply(lambda x: len([c for c in x if c.islower()]))
    df['digit_count'] = df['text'].astype(str).apply(lambda x: len([c for c in x if c.isdigit()]))
    
    # Twitter-specific features
    df['hashtag_count'] = df['text'].astype(str).apply(lambda x: len(re.findall(r'#\w+', x)))
    df['mention_count'] = df['text'].astype(str).apply(lambda x: len(re.findall(r'@\w+', x)))
    df['url_count'] = df['text'].astype(str).apply(
        lambda x: len(re.findall(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', x))
    )
    
    # Exclamation and question marks
    df['exclamation_count'] = df['text'].astype(str).apply(lambda x: x.count('!'))
    df['question_count'] = df['text'].astype(str).apply(lambda x: x.count('?'))
    
    # Stopwords (simple check)
    stopwords = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 
                 'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'be', 'been'}
    df['stopword_count'] = df['text'].astype(str).apply(
        lambda x: len([word for word in x.lower().split() if word in stopwords])
    )
    
    return df

# Extract features for both datasets
print("Extracting features from training set...")
train_df_features = extract_text_features(train_df)

print("Extracting features from validation set...")
val_df_features = extract_text_features(val_df)

print("✓ Feature extraction completed")

# Display feature statistics
print("\n--- Feature Statistics (Training Set) ---")
feature_cols = ['text_length', 'word_count', 'avg_word_length', 'hashtag_count', 
                'mention_count', 'url_count', 'exclamation_count', 'question_count']
print(train_df_features[feature_cols].describe())

# ============================================================================
# 6. FEATURE VISUALIZATION
# ============================================================================
print("\n[6/7] Creating feature visualizations...")

# Text length distribution by sentiment
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# Text length distribution
for sentiment in train_df_features['sentiment'].unique():
    data = train_df_features[train_df_features['sentiment'] == sentiment]['text_length']
    axes[0, 0].hist(data, bins=50, alpha=0.6, label=sentiment, edgecolor='black')
axes[0, 0].set_title('Text Length Distribution by Sentiment', fontsize=12, fontweight='bold')
axes[0, 0].set_xlabel('Text Length (characters)')
axes[0, 0].set_ylabel('Frequency')
axes[0, 0].legend()
axes[0, 0].set_xlim(0, 500)

# Word count distribution
for sentiment in train_df_features['sentiment'].unique():
    data = train_df_features[train_df_features['sentiment'] == sentiment]['word_count']
    axes[0, 1].hist(data, bins=50, alpha=0.6, label=sentiment, edgecolor='black')
axes[0, 1].set_title('Word Count Distribution by Sentiment', fontsize=12, fontweight='bold')
axes[0, 1].set_xlabel('Word Count')
axes[0, 1].set_ylabel('Frequency')
axes[0, 1].legend()
axes[0, 1].set_xlim(0, 100)

# Hashtag count
sentiment_hashtag = train_df_features.groupby('sentiment')['hashtag_count'].mean()
sentiment_hashtag.plot(kind='bar', ax=axes[1, 0], color='orange', edgecolor='black')
axes[1, 0].set_title('Average Hashtag Count by Sentiment', fontsize=12, fontweight='bold')
axes[1, 0].set_xlabel('Sentiment')
axes[1, 0].set_ylabel('Average Hashtag Count')
axes[1, 0].tick_params(axis='x', rotation=45)

# Mention count
sentiment_mention = train_df_features.groupby('sentiment')['mention_count'].mean()
sentiment_mention.plot(kind='bar', ax=axes[1, 1], color='purple', edgecolor='black')
axes[1, 1].set_title('Average Mention Count by Sentiment', fontsize=12, fontweight='bold')
axes[1, 1].set_xlabel('Sentiment')
axes[1, 1].set_ylabel('Average Mention Count')
axes[1, 1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig(r"C:\Users\aaditya\Desktop\sentimental analysis\feature_distributions.png", dpi=300, bbox_inches='tight')
print("✓ Feature distribution plots saved")
plt.close()

# Correlation heatmap
print("\nCreating correlation heatmap...")
numeric_features = train_df_features[feature_cols].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(numeric_features, annot=True, fmt='.2f', cmap='coolwarm', 
            square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(r"C:\Users\aaditya\Desktop\sentimental analysis\correlation_heatmap.png", dpi=300, bbox_inches='tight')
print("✓ Correlation heatmap saved")
plt.close()

# ============================================================================
# 7. SAVE PROCESSED DATA WITH FEATURES
# ============================================================================
print("\n[7/7] Saving processed data with extracted features...")

# Save to CSV
train_output_file = r"C:\Users\aaditya\Desktop\sentimental analysis\twitter_training_with_features.csv"
val_output_file = r"C:\Users\aaditya\Desktop\sentimental analysis\twitter_validation_with_features.csv"

train_df_features.to_csv(train_output_file, index=False)
val_df_features.to_csv(val_output_file, index=False)

print(f"✓ Training data with features saved: {train_output_file}")
print(f"✓ Validation data with features saved: {val_output_file}")

# ============================================================================
# 8. GENERATE SUMMARY REPORT
# ============================================================================
print("\n[8/8] Generating summary report...")

report = f"""
{'='*80}
TWITTER SENTIMENT ANALYSIS - EDA & FEATURE EXTRACTION REPORT
{'='*80}

DATASET OVERVIEW
----------------
Training Set:
  - Total Rows: {len(train_df):,}
  - Total Columns: {train_df.shape[1]}
  - Missing Values: {train_df.isnull().sum().sum()}

Validation Set:
  - Total Rows: {len(val_df):,}
  - Total Columns: {val_df.shape[1]}
  - Missing Values: {val_df.isnull().sum().sum()}

SENTIMENT DISTRIBUTION (Training)
----------------------------------
{train_sentiment_counts.to_string()}

Percentages:
{(train_sentiment_counts / len(train_df) * 100).round(2).to_string()}

SENTIMENT DISTRIBUTION (Validation)
------------------------------------
{val_sentiment_counts.to_string()}

Percentages:
{(val_sentiment_counts / len(val_df) * 100).round(2).to_string()}

TOP 10 TOPICS
-------------
{train_topic_counts.head(10).to_string()}

TEXT FEATURE STATISTICS (Training Set)
---------------------------------------
{train_df_features[feature_cols].describe().to_string()}

FEATURES EXTRACTED
------------------
1. text_length - Total character count
2. word_count - Total word count
3. avg_word_length - Average length of words
4. char_count - Character count (excluding spaces)
5. punctuation_count - Number of punctuation marks
6. uppercase_count - Number of uppercase letters
7. lowercase_count - Number of lowercase letters
8. digit_count - Number of digits
9. hashtag_count - Number of hashtags (#)
10. mention_count - Number of mentions (@)
11. url_count - Number of URLs
12. exclamation_count - Number of exclamation marks (!)
13. question_count - Number of question marks (?)
14. stopword_count - Number of common stopwords

VISUALIZATIONS GENERATED
-------------------------
1. sentiment_distribution.png - Sentiment distribution charts
2. top_topics.png - Top 15 topics bar chart
3. feature_distributions.png - Feature distribution by sentiment
4. correlation_heatmap.png - Feature correlation matrix

OUTPUT FILES
------------
1. twitter_training_with_features.csv - Training data with extracted features
2. twitter_validation_with_features.csv - Validation data with extracted features
3. eda_report.txt - This summary report

{'='*80}
Report Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
{'='*80}
"""

# Save report
report_file = r"C:\Users\aaditya\Desktop\sentimental analysis\eda_report.txt"
with open(report_file, 'w', encoding='utf-8') as f:
    f.write(report)

print(report)
print(f"\n✓ Summary report saved: {report_file}")

print("\n" + "="*80)
print("EDA AND FEATURE EXTRACTION COMPLETED SUCCESSFULLY!")
print("="*80)
print("\nGenerated Files:")
print("  1. twitter_training_with_features.csv")
print("  2. twitter_validation_with_features.csv")
print("  3. sentiment_distribution.png")
print("  4. top_topics.png")
print("  5. feature_distributions.png")
print("  6. correlation_heatmap.png")
print("  7. eda_report.txt")
print("="*80)

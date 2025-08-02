from flask import Flask, render_template, jsonify
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import re
import nltk
from collections import Counter
import os

nltk.download('stopwords')
from nltk.corpus import stopwords
stop_words = set(stopwords.words('english'))

app = Flask(__name__)

# Create a directory for static images
if not os.path.exists('static/images'):
    os.makedirs('static/images')

# Load and process data
def load_and_process_data():
    dataset = load_dataset("Hello-SimpleAI/HC3", split="train")
    chatgpt_responses = [item['chatgpt_answer'] for item in dataset if item['chatgpt_answer']]
    df = pd.DataFrame(chatgpt_responses, columns=['response'])

    # Preprocessing
    def preprocess_text(text):
        text = text.lower()
        text = re.sub(r'\n', ' ', text)
        text = re.sub(r'[^a-z\s]', '', text)
        tokens = [word for word in text.split() if word not in stop_words and len(word) > 2]
        return " ".join(tokens)

    df['cleaned'] = df['response'].apply(preprocess_text)

    # TF-IDF Vectorization
    vectorizer = TfidfVectorizer(max_features=1000)
    X = vectorizer.fit_transform(df['cleaned'])

    # KMeans Clustering
    k = 3
    kmeans = KMeans(n_clusters=k, random_state=42)
    df['cluster'] = kmeans.fit_predict(X)

    # Sentiment Analysis
    analyzer = SentimentIntensityAnalyzer()
    def get_sentiment_label(text):
        score = analyzer.polarity_scores(text)['compound']
        if score >= 0.05:
            return 'Positive'
        elif score <= -0.05:
            return 'Negative'
        else:
            return 'Neutral'

    df['sentiment'] = df['response'].apply(get_sentiment_label)

    # PCA for Visualization
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X.toarray())
    df['pca1'] = X_pca[:, 0]
    df['pca2'] = X_pca[:, 1]

    # Save PCA Scatter Plot
    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=df, x='pca1', y='pca2', hue='cluster', palette='tab10')
    plt.title('KMeans Clustering of ChatGPT Responses (PCA 2D)')
    plt.xlabel('PCA Component 1')
    plt.ylabel('PCA Component 2')
    plt.savefig('static/images/pca_clusters.png')
    plt.close()

    # Sentiment Distribution
    sentiment_counts = df['sentiment'].value_counts()

    # Top Words
    def get_frequent_words(df_subset, top_n=15):
        all_words = ' '.join(df_subset['cleaned']).split()
        most_common = Counter(all_words).most_common(top_n)
        return pd.DataFrame(most_common, columns=['word', 'count'])

    top_positive = get_frequent_words(df[df['sentiment'] == 'Positive'])
    top_negative = get_frequent_words(df[df['sentiment'] == 'Negative'])

    return df, sentiment_counts, top_positive, top_negative

# Load data once
df, sentiment_counts, top_positive, top_negative = load_and_process_data()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/sentiment_counts')
def get_sentiment_counts():
    return jsonify(sentiment_counts.to_dict())

@app.route('/api/top_positive_words')
def get_top_positive_words():
    return jsonify(top_positive.to_dict(orient='records'))

@app.route('/api/top_negative_words')
def get_top_negative_words():
    return jsonify(top_negative.to_dict(orient='records'))

@app.route('/api/pca_data')
def get_pca_data():
    pca_data = df[['pca1', 'pca2', 'cluster']].to_dict(orient='records')
    return jsonify(pca_data)

if __name__ == '__main__':
    app.run(debug=True)
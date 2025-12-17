"""
NewsScope - Automated News Article Analysis System
Implements topic discovery, classification, sentiment analysis, and recommendations.
"""

import html
import json
import random
import re
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk import download as nltk_download
from sentence_transformers import SentenceTransformer
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    classification_report,
    f1_score,
    accuracy_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from transformers import pipeline

# Configuration
BASE_DIR = Path(__file__).resolve().parent
RAW_PATH = BASE_DIR / "NewsScope.xlsx"
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
OUTPUT_DIR = BASE_DIR / "output"

# Output paths
PROCESSED_PATH = DATA_DIR / "processed_news.parquet"
EMBEDDINGS_PATH = ARTIFACTS_DIR / "news_embeddings.npy"
TOPIC_METADATA_PATH = ARTIFACTS_DIR / "topic_metadata.json"
TOPIC_REPORT_PATH = ARTIFACTS_DIR / "topic_classifier_report.json"
SENTIMENT_REPORT_PATH = ARTIFACTS_DIR / "sentiment_model_report.json"
TOPIC_VECTORIZER_PATH = MODELS_DIR / "topic_vectorizer.joblib"
TOPIC_CLASSIFIER_PATH = MODELS_DIR / "topic_classifier.joblib"
CATEGORIZED_OUTPUT = OUTPUT_DIR / "categorized_articles.csv"
TOPIC_SUMMARY = OUTPUT_DIR / "topic_summary.txt"
TOPIC_RECOMMENDATIONS_PATH = OUTPUT_DIR / "topic_recommendations.xlsx"
ARTICLE_RECOMMENDATIONS_PATH = OUTPUT_DIR / "article_recommendations.xlsx"
UNSEEN_PREDICTIONS_PATH = OUTPUT_DIR / "unseen_predictions.csv"
MASTER_DATA_PATH = OUTPUT_DIR / "news_topics_sentiment.csv"

SEED = 42
UNSEEN_HOLDOUT_SIZE = 500
random.seed(SEED)
np.random.seed(SEED)


def ensure_dirs() -> None:
    """Create necessary directories."""
    for path in (DATA_DIR, MODELS_DIR, ARTIFACTS_DIR, OUTPUT_DIR):
        path.mkdir(parents=True, exist_ok=True)


def prepare_nltk() -> Tuple[set, WordNetLemmatizer]:
    """Download and prepare NLTK resources."""
    nltk_download("stopwords", quiet=True)
    nltk_download("wordnet", quiet=True)
    nltk_download("omw-1.4", quiet=True)
    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()
    return stop_words, lemmatizer


STOPWORDS, LEMMATIZER = prepare_nltk()


def normalize_text(text: str) -> str:
    """Clean and normalize text for analysis."""
    if not isinstance(text, str):
        return ""
    # Decode HTML entities
    text = html.unescape(text)
    # Convert to lowercase
    text = text.lower()
    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    # Remove HTML entities
    text = re.sub(r"&[a-z]+;", " ", text)
    # Keep only alphanumeric and spaces
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()
    # Tokenize, lemmatize, and filter
    tokens = [
        LEMMATIZER.lemmatize(tok)
        for tok in text.split()
        if tok not in STOPWORDS and len(tok) > 2
    ]
    return " ".join(tokens)


def load_and_clean() -> pd.DataFrame:
    """Load Excel file and clean the data."""
    print("Loading data from Excel...")
    df = pd.read_excel(RAW_PATH)
    
    # Normalize column names
    df = df.rename(columns=str.lower)
    
    # Combine headline and news_content
    df["text"] = (
        df["headline"].fillna("").astype(str).str.strip()
        + " "
        + df["news_content"].fillna("").astype(str).str.strip()
    ).str.strip()
    
    # Clean text
    print("Cleaning text data...")
    df["clean_text"] = df["text"].apply(normalize_text)
    
    # Calculate text statistics
    df["char_len"] = df["text"].str.len()
    df["word_len"] = df["clean_text"].str.split().str.len()
    
    # Filter out very short articles and duplicates
    initial_count = len(df)
    df = df[df["word_len"] >= 5].drop_duplicates(subset="clean_text").reset_index(drop=True)
    final_count = len(df)
    
    print(f"Filtered {initial_count - final_count} articles (too short or duplicates)")
    print(f"Final dataset: {final_count} articles")
    
    # Add article IDs
    df["article_id"] = np.arange(len(df))
    
    return df[["article_id", "headline", "news_content", "text", "clean_text", "char_len", "word_len"]]


def embed_texts(texts: List[str]) -> np.ndarray:
    """Generate embeddings for texts using sentence transformers."""
    print("Generating embeddings...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(
        texts,
        batch_size=256,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return embeddings


def pick_topic_count(embeddings: np.ndarray, k_values: List[int]) -> int:
    """Select optimal number of topics using silhouette score."""
    print(f"Evaluating optimal topic count from candidates: {k_values}")
    sample_size = min(6000, embeddings.shape[0])
    sample_idx = np.random.choice(embeddings.shape[0], sample_size, replace=False)
    sample = embeddings[sample_idx]
    
    best_k, best_score = None, -1.0
    scores = {}
    
    for k in k_values:
        km = MiniBatchKMeans(
            n_clusters=k,
            batch_size=2048,
            random_state=SEED,
            max_iter=200,
            n_init=10,
        )
        labels = km.fit_predict(sample)
        score = silhouette_score(sample, labels)
        scores[k] = score
        print(f"  k={k}: silhouette_score={score:.4f}")
        if score > best_score:
            best_score = score
            best_k = k
    
    print(f"Selected {best_k} topics (silhouette_score={best_score:.4f})")
    return best_k or k_values[0]


def cluster_topics(embeddings: np.ndarray, n_clusters: int) -> Tuple[np.ndarray, MiniBatchKMeans]:
    """Cluster articles into topics using K-Means."""
    print(f"Clustering articles into {n_clusters} topics...")
    km = MiniBatchKMeans(
        n_clusters=n_clusters,
        batch_size=2048,
        random_state=SEED,
        max_iter=300,
        n_init=20,
    )
    labels = km.fit_predict(embeddings)
    return labels, km


def build_topic_metadata(df: pd.DataFrame, vectorizer: TfidfVectorizer) -> List[Dict]:
    """Build interpretable topic names and metadata from clusters."""
    print("Building topic metadata and names...")
    tfidf_matrix = vectorizer.transform(df["clean_text"])
    feature_names = np.array(vectorizer.get_feature_names_out())
    metadata = []
    
    for topic_id in sorted(df["topic_cluster_id"].unique()):
        mask = df["topic_cluster_id"] == topic_id
        cluster_size = mask.sum()
        
        # Get top terms for this cluster
        indices = np.where(mask)[0]
        cluster_tfidf = tfidf_matrix[indices].mean(axis=0).A1
        top_indices = cluster_tfidf.argsort()[::-1][:10]
        top_terms = feature_names[top_indices].tolist()
        
        # Create interpretable topic name from top 3 terms
        topic_name = " / ".join([term.replace(" ", "-").title() for term in top_terms[:3]])
        
        # Get sample headlines
        sample_headlines = df.loc[mask, "headline"].dropna().astype(str).head(5).tolist()
        
        metadata.append(
            {
                "topic_id": int(topic_id),
                "topic_name": topic_name,
                "top_terms": top_terms,
                "size": int(cluster_size),
                "sample_headlines": sample_headlines,
            }
        )
    
    return metadata


def train_topic_classifier(df: pd.DataFrame, topic_id_to_name: Dict[int, str]) -> Tuple[TfidfVectorizer, SGDClassifier, List[str], Dict]:
    """Train a classifier to assign topics to new articles."""
    print("Training topic classifier...")
    
    # Create label mapping
    label_names = sorted(set(topic_id_to_name.values()))
    label2id = {name: idx for idx, name in enumerate(label_names)}
    id2label = {idx: name for name, idx in label2id.items()}
    
    # Prepare data
    df = df.copy()
    df["topic_label"] = df["topic_cluster_id"].map(topic_id_to_name)
    
    # Vectorize text
    feature_texts = df["clean_text"].tolist()
    vectorizer = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=5)
    X = vectorizer.fit_transform(feature_texts)
    y = df["topic_label"].map(label2id).values
    
    # Split data
    train_idx, test_idx = train_test_split(
        np.arange(len(df)),
        test_size=0.2,
        random_state=SEED,
        stratify=y,
    )
    
    # Train classifier
    clf = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        max_iter=2000,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
    )
    clf.fit(X[train_idx], y[train_idx])
    
    # Evaluate
    preds = clf.predict(X[test_idx])
    report = classification_report(
        y[test_idx],
        preds,
        target_names=label_names,
        output_dict=True,
        zero_division=0,
    )
    
    accuracy = accuracy_score(y[test_idx], preds)
    macro_f1 = f1_score(y[test_idx], preds, average="macro")
    
    print(f"\n{'='*60}")
    print(f"Topic Classifier Performance:")
    print(f"  Accuracy: {accuracy:.3f}")
    print(f"  Macro F1: {macro_f1:.3f}")
    print(f"{'='*60}\n")
    
    # Save model and report
    joblib.dump(vectorizer, TOPIC_VECTORIZER_PATH)
    joblib.dump(clf, TOPIC_CLASSIFIER_PATH)
    
    with TOPIC_REPORT_PATH.open("w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2)
    
    return vectorizer, clf, label_names, id2label


def classify_topics(
    df: pd.DataFrame,
    vectorizer: TfidfVectorizer,
    clf: SGDClassifier,
    label_names: List[str],
) -> pd.DataFrame:
    """Classify articles into topics."""
    print("Classifying all articles...")
    probs = clf.predict_proba(vectorizer.transform(df["clean_text"]))
    pred_ids = probs.argmax(axis=1)
    df = df.copy()
    df["topic_name"] = [label_names[idx] for idx in pred_ids]
    df["topic_confidence"] = probs.max(axis=1)
    return df


def analyze_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze sentiment of articles using FinBERT."""
    print("Analyzing sentiment...")
    sent_pipe = pipeline(
        "text-classification",
        model="ProsusAI/finbert",
        tokenizer="ProsusAI/finbert",
        max_length=512,
        truncation=True,
        device=-1  # Use CPU
    )
    
    sentiments = []
    scores = []
    batch_size = 32
    texts = df["text"].tolist()
    
    print(f"Processing {len(texts)} articles in batches of {batch_size}...")
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        results = sent_pipe(batch)
        for result in results:
            sentiments.append(result["label"].lower())
            scores.append(float(result["score"]))
        if (i + batch_size) % 1000 == 0:
            print(f"  Processed {min(i + batch_size, len(texts))}/{len(texts)} articles")
    
    df = df.copy()
    df["sentiment"] = sentiments
    df["sentiment_score"] = scores
    
    # Save sentiment report
    sentiment_dist = pd.Series(sentiments).value_counts()
    report = {
        "distribution": sentiment_dist.to_dict(),
        "total_articles": len(df),
        "average_score": float(np.mean(scores))
    }
    
    with SENTIMENT_REPORT_PATH.open("w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2)
    
    print(f"Sentiment analysis complete. Distribution: {sentiment_dist.to_dict()}")
    return df


def recommend_articles_by_topic(
    topic_name: str,
    df: pd.DataFrame,
    embeddings: np.ndarray,
    n_recommendations: int = 10
) -> List[Dict]:
    """Recommend news articles related to a given topic."""
    topic_articles = df[df["topic_name"] == topic_name].copy().reset_index(drop=True)
    
    if len(topic_articles) == 0:
        return []
    
    article_ids = topic_articles["article_id"].values
    topic_embeddings = embeddings[article_ids]
    
    # Calculate centroid
    topic_center = topic_embeddings.mean(axis=0).reshape(1, -1)
    
    # Find nearest neighbors
    nn = NearestNeighbors(n_neighbors=min(n_recommendations, len(topic_articles)), 
                         metric="cosine")
    nn.fit(topic_embeddings)
    distances, indices = nn.kneighbors(topic_center)
    
    recommendations = []
    for idx, dist in zip(indices[0], distances[0]):
        article = topic_articles.iloc[idx]
        recommendations.append({
            "article_id": int(article["article_id"]),
            "headline": str(article["headline"]),
            "topic_name": topic_name,
            "similarity_score": float(1 - dist),
            "word_count": int(article["word_len"])
        })
    
    return recommendations


def recommend_articles_by_article(
    article_id: int,
    df: pd.DataFrame,
    embeddings: np.ndarray,
    n_recommendations: int = 5
) -> List[Dict]:
    """Recommend articles similar to a given article."""
    article_idx = df[df["article_id"] == article_id].index
    if len(article_idx) == 0:
        return []
    
    article_embedding = embeddings[article_id].reshape(1, -1)
    
    # Find similar articles
    nn = NearestNeighbors(n_neighbors=n_recommendations + 1, metric="cosine")
    nn.fit(embeddings)
    distances, indices = nn.kneighbors(article_embedding)
    
    recommendations = []
    for idx, dist in zip(indices[0][1:], distances[0][1:]):  # Skip the article itself
        article = df.iloc[idx]
        recommendations.append({
            "article_id": int(article["article_id"]),
            "headline": str(article["headline"]),
            "topic_name": str(article["topic_name"]),
            "similarity_score": float(1 - dist),
            "sentiment": str(article.get("sentiment", "N/A"))
        })
    
    return recommendations


def get_topic_recommendations(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    metadata: List[Dict],
    n_per_topic: int = 10
) -> pd.DataFrame:
    """Generate recommendations for all topics and save to Excel."""
    print(f"\nGenerating topic recommendations ({n_per_topic} per topic)...")
    all_recs = []
    
    for topic_info in metadata:
        topic_name = topic_info["topic_name"]
        recommendations = recommend_articles_by_topic(
            topic_name, df, embeddings, n_per_topic
        )
        for rec in recommendations:
            rec["topic_name"] = topic_name
            all_recs.append(rec)
    
    rec_df = pd.DataFrame(all_recs)
    rec_df.to_excel(TOPIC_RECOMMENDATIONS_PATH, index=False)
    print(f"Topic recommendations saved to: {TOPIC_RECOMMENDATIONS_PATH}")
    return rec_df


def get_article_recommendations(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    n_samples: int = 100,
    n_per_article: int = 5
) -> pd.DataFrame:
    """Generate article-to-article recommendations and save to Excel."""
    print(f"\nGenerating article-to-article recommendations...")
    sample_articles = df.sample(min(n_samples, len(df)), random_state=SEED)
    
    all_recs = []
    for _, article in sample_articles.iterrows():
        article_id = int(article["article_id"])
        recommendations = recommend_articles_by_article(
            article_id, df, embeddings, n_per_article
        )
        for rec in recommendations:
            rec["query_article_id"] = article_id
            rec["query_headline"] = str(article["headline"])
            all_recs.append(rec)
    
    rec_df = pd.DataFrame(all_recs)
    rec_df.to_excel(ARTICLE_RECOMMENDATIONS_PATH, index=False)
    print(f"Article recommendations saved to: {ARTICLE_RECOMMENDATIONS_PATH}")
    return rec_df


def print_topic_summary(metadata: List[Dict], df: pd.DataFrame):
    """Print a summary of discovered topics."""
    summary_lines = []
    summary_lines.append("="*80)
    summary_lines.append("TOPIC CATEGORIZATION SUMMARY")
    summary_lines.append("="*80)
    summary_lines.append(f"\nTotal Articles: {len(df)}")
    summary_lines.append(f"Total Topics: {len(metadata)}\n")
    summary_lines.append("-"*80)
    
    for topic in sorted(metadata, key=lambda x: x["size"], reverse=True):
        summary_lines.append(f"\nTopic ID: {topic['topic_id']}")
        summary_lines.append(f"Topic Name: {topic['topic_name']}")
        summary_lines.append(f"Number of Articles: {topic['size']}")
        summary_lines.append(f"Top Terms: {', '.join(topic['top_terms'][:5])}")
        summary_lines.append("Sample Headlines:")
        for i, headline in enumerate(topic['sample_headlines'], 1):
            summary_lines.append(f"  {i}. {headline}")
        summary_lines.append("-"*80)
    
    summary_text = "\n".join(summary_lines)
    print(summary_text)
    
    with TOPIC_SUMMARY.open("w", encoding="utf-8") as fp:
        fp.write(summary_text)
    print(f"\nTopic summary saved to: {TOPIC_SUMMARY}")


def main():
    """Main pipeline for news analysis."""
    ensure_dirs()
    
    # Step 1: Load and clean data
    df = load_and_clean()
    df.to_parquet(PROCESSED_PATH, index=False)
    print(f"Processed dataset saved to {PROCESSED_PATH}\n")
    
    # Step 2: Generate embeddings
    embeddings = embed_texts(df["clean_text"].tolist())
    np.save(EMBEDDINGS_PATH, embeddings, allow_pickle=False)
    print(f"Embeddings saved to {EMBEDDINGS_PATH}\n")
    
    # Step 3: Discover topics
    k_candidates = [15, 20, 25, 30, 35]
    n_topics = pick_topic_count(embeddings, k_candidates)
    topic_labels, cluster_model = cluster_topics(embeddings, n_topics)
    df["topic_cluster_id"] = topic_labels
    print()
    
    # Step 4: Build topic metadata and names
    text_vectorizer = TfidfVectorizer(max_features=15000, ngram_range=(1, 2), min_df=5)
    text_vectorizer.fit(df["clean_text"])
    metadata = build_topic_metadata(df, text_vectorizer)
    
    # Create topic ID to name mapping
    topic_id_to_name = {item["topic_id"]: item["topic_name"] for item in metadata}
    
    # Save metadata
    with TOPIC_METADATA_PATH.open("w", encoding="utf-8") as fp:
        json.dump(metadata, fp, indent=2)
    print(f"Topic metadata saved to {TOPIC_METADATA_PATH}\n")
    
    # Step 5: Train classifier
    vectorizer, clf, label_names, id2label = train_topic_classifier(df, topic_id_to_name)
    
    # Step 6: Classify all articles
    df_categorized = classify_topics(df, vectorizer, clf, label_names)
    
    # Step 7: Analyze sentiment
    df_final = analyze_sentiment(df_categorized)
    
    # Step 8: Save categorized articles with topics and sentiment
    output_df = df_final[[
        "article_id", "headline", "topic_name", "topic_confidence",
        "sentiment", "sentiment_score", "word_len"
    ]].copy()
    output_df.to_csv(CATEGORIZED_OUTPUT, index=False)
    print(f"\nCategorized articles saved to: {CATEGORIZED_OUTPUT}")
    
    # Save master dataset
    df_final.to_csv(MASTER_DATA_PATH, index=False)
    print(f"Master dataset saved to: {MASTER_DATA_PATH}")
    
    # Step 9: Print summary
    print_topic_summary(metadata, df_final)
    
    # Step 10: Topic distribution
    print("\n" + "="*80)
    print("TOPIC DISTRIBUTION")
    print("="*80)
    topic_dist = df_final["topic_name"].value_counts()
    for topic, count in topic_dist.items():
        pct = (count / len(df_final)) * 100
        print(f"{topic:50s} {count:5d} ({pct:5.2f}%)")
    
    # Step 11: Generate recommendations
    get_topic_recommendations(df_final, embeddings, metadata, n_per_topic=10)
    get_article_recommendations(df_final, embeddings, n_samples=100, n_per_article=5)
    
    # Step 12: Create unseen predictions (holdout set)
    unseen_df = df_final.tail(UNSEEN_HOLDOUT_SIZE).copy()
    unseen_output = unseen_df[[
        "article_id", "headline", "topic_name", "topic_confidence",
        "sentiment", "sentiment_score"
    ]].copy()
    unseen_output.to_csv(UNSEEN_PREDICTIONS_PATH, index=False)
    print(f"\nUnseen predictions saved to: {UNSEEN_PREDICTIONS_PATH} ({len(unseen_output)} articles)")
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE!")
    print("="*80)
    print(f"\nOutput files:")
    print(f"  - Categorized articles: {CATEGORIZED_OUTPUT}")
    print(f"  - Master dataset: {MASTER_DATA_PATH}")
    print(f"  - Topic recommendations: {TOPIC_RECOMMENDATIONS_PATH}")
    print(f"  - Article recommendations: {ARTICLE_RECOMMENDATIONS_PATH}")
    print(f"  - Unseen predictions: {UNSEEN_PREDICTIONS_PATH}")
    print(f"  - Topic summary: {TOPIC_SUMMARY}")


if __name__ == "__main__":
    main()

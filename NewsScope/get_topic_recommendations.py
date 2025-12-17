
import json
from pathlib import Path
from typing import List, Dict
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

# Configuration
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
OUTPUT_DIR = BASE_DIR / "output"

EMBEDDINGS_PATH = ARTIFACTS_DIR / "news_embeddings.npy"
CATEGORIZED_PATH = OUTPUT_DIR / "categorized_articles.csv"
TOPIC_METADATA_PATH = ARTIFACTS_DIR / "topic_metadata.json"


def load_data():
    """Load embeddings, categorized articles, and topic metadata."""
    print("Loading data...")
    embeddings = np.load(EMBEDDINGS_PATH)
    df = pd.read_csv(CATEGORIZED_PATH)
    
    with TOPIC_METADATA_PATH.open("r", encoding="utf-8") as fp:
        metadata = json.load(fp)
    
    print(f"Loaded {len(df)} articles with {len(metadata)} topics")
    return embeddings, df, metadata


def recommend_articles_by_topic(
    topic_name: str,
    df: pd.DataFrame,
    embeddings: np.ndarray,
    n_recommendations: int = 10
) -> List[Dict]:
    """
    Recommend news articles related to a given topic.
    
    Args:
        topic_name: Name of the topic to get recommendations for
        df: DataFrame with categorized articles
        embeddings: Article embeddings array
        n_recommendations: Number of articles to recommend
    
    Returns:
        List of recommended articles with metadata
    """
    # Filter articles by topic
    topic_articles = df[df["topic_name"] == topic_name].copy().reset_index(drop=True)
    
    if len(topic_articles) == 0:
        print(f"No articles found for topic: {topic_name}")
        return []
    
    # Get embeddings for articles in this topic
    # Use article_id to map to embeddings array (article_id should match array index)
    article_ids = topic_articles["article_id"].values
    topic_embeddings = embeddings[article_ids]
    
    # Calculate centroid of topic embeddings (topic center)
    topic_center = topic_embeddings.mean(axis=0).reshape(1, -1)
    
    # Use NearestNeighbors to find most similar articles
    nn = NearestNeighbors(
        n_neighbors=min(n_recommendations, len(topic_articles)), 
        metric="cosine"
    )
    nn.fit(topic_embeddings)
    
    # Find nearest neighbors to topic center
    distances, indices = nn.kneighbors(topic_center)
    
    # Get recommended articles
    recommendations = []
    for idx, dist in zip(indices[0], distances[0]):
        # idx is the position in the filtered topic_articles DataFrame
        article = topic_articles.iloc[idx]
        recommendations.append({
            "article_id": int(article["article_id"]),
            "headline": str(article["headline"]),
            "topic_name": topic_name,
            "topic_confidence": float(article["topic_confidence"]),
            "similarity_score": float(1 - dist),  # Convert distance to similarity
            "word_count": int(article["word_len"])
        })
    
    return recommendations


def list_available_topics(metadata: List[Dict]):
    """List all available topics."""
    print("\nAvailable Topics:")
    print("=" * 80)
    for i, topic in enumerate(metadata, 1):
        print(f"{i:2d}. {topic['topic_name']:50s} ({topic['size']:5d} articles)")


def main():
    """Main function to get topic recommendations."""
    import sys
    
    # Load data
    embeddings, df, metadata = load_data()
    
    # List available topics if no argument provided
    if len(sys.argv) < 2:
        list_available_topics(metadata)
        print("\nUsage: python get_topic_recommendations.py <topic_name> [n_recommendations]")
        print("Example: python get_topic_recommendations.py 'Star / Year / Show' 5")
        return
    
    # Get topic name from command line
    topic_name = sys.argv[1]
    n_recommendations = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    
    # Check if topic exists
    available_topics = [t["topic_name"] for t in metadata]
    if topic_name not in available_topics:
        print(f"\nError: Topic '{topic_name}' not found.")
        print("\nAvailable topics:")
        for topic in available_topics:
            print(f"  - {topic}")
        return
    
    # Get recommendations
    print(f"\nGetting {n_recommendations} recommendations for topic: {topic_name}")
    print("=" * 80)
    
    recommendations = recommend_articles_by_topic(
        topic_name, df, embeddings, n_recommendations
    )
    
    if not recommendations:
        print("No recommendations found.")
        return
    
    # Print recommendations
    print(f"\nTop {len(recommendations)} Recommended Articles:")
    print("=" * 80)
    for i, rec in enumerate(recommendations, 1):
        print(f"\n{i}. [{rec['similarity_score']:.3f}] {rec['headline']}")
        print(f"   Article ID: {rec['article_id']} | "
              f"Confidence: {rec['topic_confidence']:.3f} | "
              f"Words: {rec['word_count']}")


if __name__ == "__main__":
    main()


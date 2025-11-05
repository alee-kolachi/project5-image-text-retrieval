"""
Retrieval engine for multimodal search.
Implements text-to-image, image-to-image, and hybrid search.
"""

import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Union, Literal, Optional
from PIL import Image
import logging

from config import SEARCH
from src.embedder import CLIPEmbedder
from src.indexer import ImageIndexer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MultimodalRetriever:
    """
    Semantic search engine for images using text or image queries.
    Supports multiple similarity metrics and result ranking.
    """
    
    def __init__(
        self, 
        embedder: Optional[CLIPEmbedder] = None,
        indexer: Optional[ImageIndexer] = None
    ):
        """
        Initialize retriever with embedder and index.
        
        Args:
            embedder: CLIPEmbedder instance
            indexer: ImageIndexer instance (will load index automatically)
        """
        self.embedder = embedder or CLIPEmbedder()
        self.indexer = indexer or ImageIndexer(self.embedder)
        
        # Load index if not already loaded
        if self.indexer.embeddings is None:
            try:
                self.indexer.load_index()
            except Exception as e:
                logger.error(f"Failed to load index: {e}")
                raise ValueError(
                    "No index found. Please run 'python embed_dataset.py' first."
                )
    
    def search_by_text(
        self,
        query: str,
        top_k: int = SEARCH.TOP_K,
        min_score: float = SEARCH.MIN_SIMILARITY_THRESHOLD
    ) -> List[Dict[str, Any]]:
        """
        Search images using text query.
        
        Args:
            query: Text search query
            top_k: Number of results to return
            min_score: Minimum similarity threshold
            
        Returns:
            List of result dictionaries with image paths, scores, and metadata
        """
        logger.info(f"Text query: '{query}'")
        
        # Generate query embedding
        query_embedding = self.embedder.embed_text(query)
        
        # Compute similarities
        similarities = self._compute_similarities(query_embedding)
        
        # Get top results
        results = self._rank_and_filter(similarities, top_k, min_score)
        
        logger.info(f"Found {len(results)} results")
        return results
    
    def search_by_image(
        self,
        image: Union[str, Path, Image.Image],
        top_k: int = SEARCH.TOP_K,
        min_score: float = SEARCH.MIN_SIMILARITY_THRESHOLD,
        exclude_self: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Search similar images using an image query.
        
        Args:
            image: Image path or PIL Image object
            top_k: Number of results to return
            min_score: Minimum similarity threshold
            exclude_self: Exclude the query image from results
            
        Returns:
            List of result dictionaries with image paths, scores, and metadata
        """
        logger.info(f"Image query: {image if isinstance(image, str) else 'PIL Image'}")
        
        # Generate query embedding
        query_embedding = self.embedder.embed_image(image)
        
        # Compute similarities
        similarities = self._compute_similarities(query_embedding)
        
        # Get top results
        results = self._rank_and_filter(similarities, top_k + 1, min_score)
        
        # Exclude query image if it's in the index
        if exclude_self and isinstance(image, (str, Path)):
            query_path = str(Path(image).resolve())
            results = [
                r for r in results 
                if str(Path(r['path']).resolve()) != query_path
            ][:top_k]
        
        logger.info(f"Found {len(results)} results")
        return results
    
    def search_hybrid(
        self,
        text_query: Optional[str] = None,
        image_query: Optional[Union[str, Path, Image.Image]] = None,
        text_weight: float = 0.5,
        top_k: int = SEARCH.TOP_K,
        min_score: float = SEARCH.MIN_SIMILARITY_THRESHOLD
    ) -> List[Dict[str, Any]]:
        """
        Hybrid search combining text and image queries.
        
        Args:
            text_query: Text search query
            image_query: Image path or PIL Image object
            text_weight: Weight for text similarity (0-1), image gets (1-text_weight)
            top_k: Number of results to return
            min_score: Minimum similarity threshold
            
        Returns:
            List of result dictionaries with combined scores
        """
        if text_query is None and image_query is None:
            raise ValueError("At least one of text_query or image_query must be provided")
        
        logger.info(f"Hybrid query - Text: '{text_query}', Image: {image_query is not None}")
        
        # Initialize similarity scores
        similarities = np.zeros(len(self.indexer.embeddings))
        
        # Add text similarity if provided
        if text_query:
            text_embedding = self.embedder.embed_text(text_query)
            text_similarities = self._compute_similarities(text_embedding)
            similarities += text_weight * text_similarities
        
        # Add image similarity if provided
        if image_query:
            image_embedding = self.embedder.embed_image(image_query)
            image_similarities = self._compute_similarities(image_embedding)
            similarities += (1 - text_weight) * image_similarities
        
        # Get top results
        results = self._rank_and_filter(similarities, top_k, min_score)
        
        logger.info(f"Found {len(results)} results")
        return results
    
    def _compute_similarities(
        self, 
        query_embedding: np.ndarray
    ) -> np.ndarray:
        """
        Compute similarity scores between query and all indexed embeddings.
        
        Args:
            query_embedding: Query embedding vector
            
        Returns:
            Array of similarity scores
        """
        if SEARCH.SIMILARITY_METRIC == "cosine":
            # Cosine similarity (assumes normalized embeddings)
            similarities = np.dot(self.indexer.embeddings, query_embedding)
        
        elif SEARCH.SIMILARITY_METRIC == "euclidean":
            # Negative Euclidean distance (convert to similarity)
            distances = np.linalg.norm(
                self.indexer.embeddings - query_embedding, 
                axis=1
            )
            similarities = -distances
        
        else:
            raise ValueError(f"Unknown similarity metric: {SEARCH.SIMILARITY_METRIC}")
        
        return similarities
    
    def _rank_and_filter(
        self,
        similarities: np.ndarray,
        top_k: int,
        min_score: float
    ) -> List[Dict[str, Any]]:
        """
        Rank results by similarity and apply filtering.
        
        Args:
            similarities: Array of similarity scores
            top_k: Number of results to return
            min_score: Minimum similarity threshold
            
        Returns:
            List of result dictionaries
        """
        # Get top-k indices
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        # Build results
        results = []
        for idx in top_indices:
            score = float(similarities[idx])
            
            # Apply minimum score threshold
            if score < min_score:
                continue
            
            image_path = self.indexer.image_paths[idx]
            metadata = self.indexer.metadata.get(str(image_path), {})
            
            result = {
                "path": str(image_path),
                "score": score,
                "rank": len(results) + 1
            }
            
            # Add metadata if configured
            if SEARCH.RETURN_METADATA:
                result["metadata"] = metadata
            
            results.append(result)
        
        return results
    
    def get_index_stats(self) -> Dict[str, Any]:
        """Get retrieval system statistics."""
        return {
            "num_indexed_images": len(self.indexer.image_paths),
            "embedding_dimension": self.indexer.embeddings.shape[1],
            "similarity_metric": SEARCH.SIMILARITY_METRIC,
            "model_name": self.embedder.model_name
        }
    
    def search(
        self,
        query: Union[str, Path, Image.Image],
        mode: Literal["auto", "text", "image"] = "auto",
        top_k: int = SEARCH.TOP_K,
        min_score: float = SEARCH.MIN_SIMILARITY_THRESHOLD
    ) -> List[Dict[str, Any]]:
        """
        Universal search interface with automatic mode detection.
        
        Args:
            query: Text string, image path, or PIL Image
            mode: Search mode ('auto', 'text', or 'image')
            top_k: Number of results to return
            min_score: Minimum similarity threshold
            
        Returns:
            List of result dictionaries
        """
        # Auto-detect mode if needed
        if mode == "auto":
            if isinstance(query, str) and not Path(query).exists():
                mode = "text"
            else:
                mode = "image"
        
        # Route to appropriate search method
        if mode == "text":
            if not isinstance(query, str):
                raise ValueError("Text mode requires string query")
            return self.search_by_text(query, top_k, min_score)
        
        elif mode == "image":
            return self.search_by_image(query, top_k, min_score)
        
        else:
            raise ValueError(f"Unknown search mode: {mode}")


if __name__ == "__main__":
    # Test retriever
    retriever = MultimodalRetriever()
    
    # Show stats
    stats = retriever.get_index_stats()
    print("=== Retriever Statistics ===")
    for key, value in stats.items():
        print(f"{key}: {value}")
    
    # Test text search
    print("\n=== Testing Text Search ===")
    results = retriever.search_by_text("sunset beach", top_k=5)
    for i, result in enumerate(results, 1):
        print(f"{i}. {result['path']} (score: {result['score']:.4f})")
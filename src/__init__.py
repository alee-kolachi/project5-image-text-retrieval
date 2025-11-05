"""
Image-Text Retrieval System
A production-grade multimodal search engine using CLIP.
"""

from src.embedder import CLIPEmbedder
from src.indexer import ImageIndexer
from src.retriever import MultimodalRetriever

__version__ = "1.0.0"
__all__ = ["CLIPEmbedder", "ImageIndexer", "MultimodalRetriever"]
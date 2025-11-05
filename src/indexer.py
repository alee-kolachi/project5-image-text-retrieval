"""
Vector index builder for efficient similarity search.
Manages embedding storage, indexing, and metadata handling.
"""

import numpy as np
import pickle
import json
from pathlib import Path
from typing import Dict, List, Optional, Any
from tqdm import tqdm
import logging

from config import PATHS, MODEL
from src.embedder import CLIPEmbedder

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ImageIndexer:
    """
    Builds and manages vector index for image-text retrieval.
    Handles embedding generation, storage, and metadata management.
    """
    
    def __init__(self, embedder: Optional[CLIPEmbedder] = None):
        """
        Initialize indexer with embedder.
        
        Args:
            embedder: CLIPEmbedder instance (creates new one if None)
        """
        self.embedder = embedder or CLIPEmbedder()
        self.embeddings: Optional[np.ndarray] = None
        self.image_paths: List[Path] = []
        self.metadata: Dict[str, Any] = {}
    
    def collect_images(self) -> List[Path]:
        """
        Collect all valid image files from data directory.
        
        Returns:
            List of image file paths
        """
        image_extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
        images = []
        
        logger.info(f"Scanning for images in: {PATHS.IMAGES_DIR}")
        
        for ext in image_extensions:
            images.extend(PATHS.IMAGES_DIR.glob(f"*{ext}"))
            images.extend(PATHS.IMAGES_DIR.glob(f"*{ext.upper()}"))
        
        logger.info(f"Found {len(images)} images")
        return sorted(images)
    
    def load_metadata(self) -> Dict[str, Any]:
        """
        Load metadata from JSON file if available.
        
        Returns:
            Dictionary mapping image filenames to metadata
        """
        if not PATHS.METADATA_FILE.exists():
            logger.info("No metadata file found, proceeding without metadata")
            return {}
        
        try:
            with open(PATHS.METADATA_FILE, 'r') as f:
                metadata = json.load(f)
            logger.info(f"Loaded metadata for {len(metadata)} images")
            return metadata
        except Exception as e:
            logger.error(f"Failed to load metadata: {e}")
            return {}
    
    def build_index(self, batch_size: int = 32, force_rebuild: bool = False) -> None:
        """
        Build complete index from image directory.
        
        Args:
            batch_size: Number of images to process in each batch
            force_rebuild: Rebuild even if index exists
        """
        # Check if index already exists
        if not force_rebuild and self._index_exists():
            logger.info("Index already exists. Use force_rebuild=True to recreate.")
            self.load_index()
            return
        
        logger.info("Starting index build process...")
        
        # Collect images
        self.image_paths = self.collect_images()
        
        if not self.image_paths:
            raise ValueError(f"No images found in {PATHS.IMAGES_DIR}")
        
        # Load metadata
        metadata_dict = self.load_metadata()
        
        # Generate embeddings
        logger.info("Generating embeddings...")
        embeddings_list = []
        valid_paths = []
        
        for i in tqdm(range(0, len(self.image_paths), batch_size)):
            batch_paths = self.image_paths[i:i + batch_size]
            
            try:
                batch_embeddings = self.embedder.embed_images_batch(batch_paths, batch_size=len(batch_paths))
                embeddings_list.append(batch_embeddings)
                valid_paths.extend(batch_paths)
            except Exception as e:
                logger.error(f"Failed to process batch {i//batch_size}: {e}")
                continue
        
        if not embeddings_list:
            raise ValueError("Failed to generate any embeddings")
        
        # Combine all embeddings
        self.embeddings = np.vstack(embeddings_list)
        self.image_paths = valid_paths
        
        # Build metadata index
        self.metadata = {}
        for path in self.image_paths:
            filename = path.name
            self.metadata[str(path)] = metadata_dict.get(filename, {
                "filename": filename,
                "path": str(path)
            })
        
        logger.info(f"✓ Built index with {len(self.image_paths)} images")
        logger.info(f"  Embedding shape: {self.embeddings.shape}")
        
        # Save index
        self.save_index()
    
    def save_index(self) -> None:
        """Save index to disk."""
        try:
            # Save embeddings
            np.save(PATHS.EMBEDDINGS_FILE, self.embeddings)
            logger.info(f"✓ Saved embeddings to {PATHS.EMBEDDINGS_FILE}")
            
            # Save image paths
            with open(PATHS.IMAGE_PATHS_FILE, 'wb') as f:
                pickle.dump(self.image_paths, f)
            logger.info(f"✓ Saved image paths to {PATHS.IMAGE_PATHS_FILE}")
            
            # Save metadata
            with open(PATHS.METADATA_CACHE_FILE, 'wb') as f:
                pickle.dump(self.metadata, f)
            logger.info(f"✓ Saved metadata to {PATHS.METADATA_CACHE_FILE}")
            
            # Save index info
            index_info = {
                "num_images": len(self.image_paths),
                "embedding_dim": self.embeddings.shape[1],
                "model_name": MODEL.MODEL_NAME,
                "normalized": MODEL.NORMALIZE_EMBEDDINGS
            }
            
            info_path = PATHS.INDEX_DIR / "index_info.json"
            with open(info_path, 'w') as f:
                json.dump(index_info, f, indent=2)
            logger.info(f"✓ Saved index info to {info_path}")
            
        except Exception as e:
            logger.error(f"Failed to save index: {e}")
            raise
    
    def load_index(self) -> None:
        """Load index from disk."""
        try:
            # Load embeddings
            self.embeddings = np.load(PATHS.EMBEDDINGS_FILE)
            logger.info(f"✓ Loaded embeddings: {self.embeddings.shape}")
            
            # Load image paths
            with open(PATHS.IMAGE_PATHS_FILE, 'rb') as f:
                self.image_paths = pickle.load(f)
            logger.info(f"✓ Loaded {len(self.image_paths)} image paths")
            
            # Load metadata
            with open(PATHS.METADATA_CACHE_FILE, 'rb') as f:
                self.metadata = pickle.load(f)
            logger.info(f"✓ Loaded metadata for {len(self.metadata)} images")
            
        except Exception as e:
            logger.error(f"Failed to load index: {e}")
            raise
    
    def _index_exists(self) -> bool:
        """Check if index files exist."""
        return (
            PATHS.EMBEDDINGS_FILE.exists() and 
            PATHS.IMAGE_PATHS_FILE.exists() and 
            PATHS.METADATA_CACHE_FILE.exists()
        )
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get index statistics.
        
        Returns:
            Dictionary with index statistics
        """
        if self.embeddings is None:
            return {"status": "not_loaded"}
        
        return {
            "status": "loaded",
            "num_images": len(self.image_paths),
            "embedding_dim": self.embeddings.shape[1],
            "total_size_mb": self.embeddings.nbytes / (1024 * 1024),
            "has_metadata": len(self.metadata) > 0
        }
    
    def add_images(self, new_image_paths: List[Path]) -> None:
        """
        Add new images to existing index (incremental update).
        
        Args:
            new_image_paths: List of new image paths to add
        """
        if not self._index_exists():
            raise ValueError("No existing index found. Use build_index() first.")
        
        # Load existing index if not already loaded
        if self.embeddings is None:
            self.load_index()
        
        logger.info(f"Adding {len(new_image_paths)} new images to index...")
        
        # Generate embeddings for new images
        new_embeddings = self.embedder.embed_images_batch(new_image_paths)
        
        # Append to existing embeddings
        self.embeddings = np.vstack([self.embeddings, new_embeddings])
        self.image_paths.extend(new_image_paths)
        
        # Update metadata
        for path in new_image_paths:
            self.metadata[str(path)] = {
                "filename": path.name,
                "path": str(path)
            }
        
        logger.info(f"✓ Updated index: {len(self.image_paths)} total images")
        
        # Save updated index
        self.save_index()


if __name__ == "__main__":
    # Build index
    indexer = ImageIndexer()
    indexer.build_index(batch_size=32, force_rebuild=False)
    
    # Show statistics
    stats = indexer.get_stats()
    print("\n=== Index Statistics ===")
    for key, value in stats.items():
        print(f"{key}: {value}")
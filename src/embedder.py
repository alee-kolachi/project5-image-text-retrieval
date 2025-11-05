"""
CLIP-based embedding generator for images and text.
Handles model loading, preprocessing, and feature extraction.
"""

import torch
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Union, List
from transformers import CLIPProcessor, CLIPModel
import logging

from config import MODEL

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CLIPEmbedder:
    """
    Wrapper for CLIP model to generate embeddings for images and text.
    Supports batch processing and automatic device management.
    """
    
    def __init__(self, model_name: str = MODEL.MODEL_NAME, device: str = MODEL.DEVICE):
        """
        Initialize CLIP model and processor.
        
        Args:
            model_name: HuggingFace model identifier
            device: Device to run model on ('cuda' or 'cpu')
        """
        self.device = device
        self.model_name = model_name
        
        logger.info(f"Loading CLIP model: {model_name}")
        logger.info(f"Using device: {device}")
        
        try:
            self.model = CLIPModel.from_pretrained(model_name).to(device)
            self.processor = CLIPProcessor.from_pretrained(model_name)
            self.model.eval()  # Set to evaluation mode
            logger.info("✓ Model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def embed_image(self, image: Union[str, Path, Image.Image]) -> np.ndarray:
        """
        Generate embedding for a single image.
        
        Args:
            image: Image path or PIL Image object
            
        Returns:
            Normalized embedding vector (numpy array)
        """
        try:
            # Load image if path provided
            if isinstance(image, (str, Path)):
                image = Image.open(image).convert("RGB")
            
            # Preprocess and generate embedding
            inputs = self.processor(images=image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                image_features = self.model.get_image_features(**inputs)
            
            # Normalize if configured
            if MODEL.NORMALIZE_EMBEDDINGS:
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            
            return image_features.cpu().numpy().flatten()
        
        except Exception as e:
            logger.error(f"Failed to embed image: {e}")
            raise
    
    def embed_text(self, text: str) -> np.ndarray:
        """
        Generate embedding for text query.
        
        Args:
            text: Text string to embed
            
        Returns:
            Normalized embedding vector (numpy array)
        """
        try:
            inputs = self.processor(text=[text], return_tensors="pt", padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                text_features = self.model.get_text_features(**inputs)
            
            # Normalize if configured
            if MODEL.NORMALIZE_EMBEDDINGS:
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            
            return text_features.cpu().numpy().flatten()
        
        except Exception as e:
            logger.error(f"Failed to embed text: {e}")
            raise
    
    def embed_images_batch(
        self, 
        images: List[Union[str, Path, Image.Image]], 
        batch_size: int = 32
    ) -> np.ndarray:
        """
        Generate embeddings for multiple images efficiently.
        
        Args:
            images: List of image paths or PIL Images
            batch_size: Number of images to process at once
            
        Returns:
            Array of embeddings (shape: [num_images, embedding_dim])
        """
        embeddings = []
        
        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]
            
            # Load images in batch
            pil_images = []
            for img in batch:
                if isinstance(img, (str, Path)):
                    try:
                        pil_images.append(Image.open(img).convert("RGB"))
                    except Exception as e:
                        logger.warning(f"Skipping corrupted image: {img} - {e}")
                        continue
                else:
                    pil_images.append(img)
            
            if not pil_images:
                continue
            
            # Process batch
            try:
                inputs = self.processor(images=pil_images, return_tensors="pt", padding=True)
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                with torch.no_grad():
                    batch_features = self.model.get_image_features(**inputs)
                
                # Normalize if configured
                if MODEL.NORMALIZE_EMBEDDINGS:
                    batch_features = batch_features / batch_features.norm(dim=-1, keepdim=True)
                
                embeddings.append(batch_features.cpu().numpy())
            
            except Exception as e:
                logger.error(f"Failed to process batch {i//batch_size}: {e}")
                continue
        
        if not embeddings:
            raise ValueError("No valid embeddings generated")
        
        return np.vstack(embeddings)
    
    def embed_texts_batch(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Generate embeddings for multiple text queries.
        
        Args:
            texts: List of text strings
            batch_size: Number of texts to process at once
            
        Returns:
            Array of embeddings (shape: [num_texts, embedding_dim])
        """
        embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            
            try:
                inputs = self.processor(text=batch, return_tensors="pt", padding=True)
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                with torch.no_grad():
                    batch_features = self.model.get_text_features(**inputs)
                
                # Normalize if configured
                if MODEL.NORMALIZE_EMBEDDINGS:
                    batch_features = batch_features / batch_features.norm(dim=-1, keepdim=True)
                
                embeddings.append(batch_features.cpu().numpy())
            
            except Exception as e:
                logger.error(f"Failed to process text batch {i//batch_size}: {e}")
                continue
        
        if not embeddings:
            raise ValueError("No valid text embeddings generated")
        
        return np.vstack(embeddings)
    
    @property
    def embedding_dim(self) -> int:
        """Get the dimension of embeddings produced by this model."""
        return self.model.config.projection_dim


if __name__ == "__main__":
    # Test the embedder
    embedder = CLIPEmbedder()
    
    # Test text embedding
    text_emb = embedder.embed_text("a beautiful sunset over the ocean")
    print(f"Text embedding shape: {text_emb.shape}")
    print(f"Text embedding norm: {np.linalg.norm(text_emb):.4f}")
    
    # Test with sample image if available
    from config import PATHS
    sample_images = list(PATHS.IMAGES_DIR.glob("*.*"))[:5]
    
    if sample_images:
        print(f"\nTesting with {len(sample_images)} sample images...")
        img_emb = embedder.embed_image(sample_images[0])
        print(f"Image embedding shape: {img_emb.shape}")
        print(f"Image embedding norm: {np.linalg.norm(img_emb):.4f}")
        
        # Test batch processing
        batch_embs = embedder.embed_images_batch(sample_images)
        print(f"\nBatch embeddings shape: {batch_embs.shape}")
    else:
        print("\nNo sample images found for testing.")
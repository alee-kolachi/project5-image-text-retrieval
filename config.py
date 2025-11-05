"""
Configuration management for Image-Text Retrieval System.
Centralized settings for paths, model parameters, and search configs.
"""

import os
from pathlib import Path
from dataclasses import dataclass
from typing import Literal


@dataclass
class PathConfig:
    """File system paths configuration."""
    
    # Root directories
    ROOT_DIR: Path = Path(__file__).parent
    DATA_DIR: Path = ROOT_DIR / "data"
    IMAGES_DIR: Path = DATA_DIR / "images"
    INDEX_DIR: Path = ROOT_DIR / "index"
    
    # Data files
    METADATA_FILE: Path = DATA_DIR / "metadata.json"
    
    # Index files
    EMBEDDINGS_FILE: Path = INDEX_DIR / "embeddings.npy"
    IMAGE_PATHS_FILE: Path = INDEX_DIR / "image_paths.pkl"
    METADATA_CACHE_FILE: Path = INDEX_DIR / "metadata.pkl"
    
    def __post_init__(self):
        """Create directories if they don't exist."""
        self.DATA_DIR.mkdir(exist_ok=True)
        self.IMAGES_DIR.mkdir(exist_ok=True)
        self.INDEX_DIR.mkdir(exist_ok=True)


@dataclass
class ModelConfig:
    """Model and embedding configuration."""
    
    # CLIP model selection
    MODEL_NAME: str = "openai/clip-vit-base-patch32"
    # Alternative: "laion/CLIP-ViT-B-32-laion2B-s34B-b79K" for better performance
    
    # Device configuration
    DEVICE: str = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"
    
    # Embedding parameters
    EMBEDDING_DIM: int = 512  # CLIP ViT-B/32 dimension
    NORMALIZE_EMBEDDINGS: bool = True
    
    # Image preprocessing
    IMAGE_SIZE: int = 224
    MAX_IMAGE_SIZE_MB: int = 10


@dataclass
class SearchConfig:
    """Search and retrieval configuration."""
    
    # Search parameters
    TOP_K: int = 10
    SIMILARITY_METRIC: Literal["cosine", "euclidean"] = "cosine"
    MIN_SIMILARITY_THRESHOLD: float = 0.1
    
    # Supported search modes
    SEARCH_MODES: tuple = ("text", "image", "hybrid")
    
    # Result formatting
    SHOW_SCORES: bool = True
    RETURN_METADATA: bool = True


@dataclass
class UIConfig:
    """Streamlit UI configuration."""
    
    PAGE_TITLE: str = "Multimodal Search Engine"
    PAGE_ICON: str = "🔍"
    LAYOUT: str = "wide"
    
    # Display settings
    RESULTS_PER_ROW: int = 3
    MAX_DISPLAY_RESULTS: int = 20
    THUMBNAIL_SIZE: tuple = (300, 300)
    
    # Upload settings
    ALLOWED_EXTENSIONS: tuple = ("jpg", "jpeg", "png", "webp")
    MAX_UPLOAD_SIZE_MB: int = 5


# Global configuration instances
PATHS = PathConfig()
MODEL = ModelConfig()
SEARCH = SearchConfig()
UI = UIConfig()


def validate_setup() -> dict[str, bool]:
    """
    Validate that the system is properly set up.
    
    Returns:
        Dictionary with validation results for each component.
    """
    validation = {
        "images_directory_exists": PATHS.IMAGES_DIR.exists(),
        "has_images": len(list(PATHS.IMAGES_DIR.glob("*.*"))) > 0 if PATHS.IMAGES_DIR.exists() else False,
        "index_exists": PATHS.EMBEDDINGS_FILE.exists() and PATHS.IMAGE_PATHS_FILE.exists(),
        "config_valid": True
    }
    
    return validation


def get_image_count() -> int:
    """Get total number of images in dataset."""
    if not PATHS.IMAGES_DIR.exists():
        return 0
    
    image_extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
    return len([
        f for f in PATHS.IMAGES_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in image_extensions
    ])


if __name__ == "__main__":
    # Configuration validation script
    print("=== Image-Text Retrieval System Configuration ===\n")
    
    print(f"Root Directory: {PATHS.ROOT_DIR}")
    print(f"Images Directory: {PATHS.IMAGES_DIR}")
    print(f"Index Directory: {PATHS.INDEX_DIR}")
    print(f"\nModel: {MODEL.MODEL_NAME}")
    print(f"Device: {MODEL.DEVICE}")
    print(f"\nImage Count: {get_image_count()}")
    
    print("\n=== Validation Results ===")
    validation = validate_setup()
    for check, status in validation.items():
        status_icon = "✓" if status else "✗"
        print(f"{status_icon} {check.replace('_', ' ').title()}: {status}")
    
    if not all(validation.values()):
        print("\n⚠️  Warning: System not fully configured. Run setup steps.")
"""
Dataset embedding script - Build searchable index from images.
Run this script first to process all images and create the vector index.

Usage:
    python embed_dataset.py [--batch-size 32] [--force-rebuild]
"""

import argparse
import logging
from pathlib import Path

from config import PATHS, get_image_count, validate_setup
from src.indexer import ImageIndexer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main embedding workflow."""
    parser = argparse.ArgumentParser(
        description="Build vector index for image-text retrieval system"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Number of images to process in each batch (default: 32)"
    )
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Force rebuild even if index already exists"
    )
    
    args = parser.parse_args()
    
    # Validate setup
    logger.info("=== Image-Text Retrieval System - Index Builder ===\n")
    
    validation = validate_setup()
    
    if not validation["images_directory_exists"]:
        logger.error(f"❌ Images directory not found: {PATHS.IMAGES_DIR}")
        logger.info(f"   Please create the directory and add images.")
        return
    
    if not validation["has_images"]:
        logger.error(f"❌ No images found in: {PATHS.IMAGES_DIR}")
        logger.info(f"   Please add images to index.")
        return
    
    image_count = get_image_count()
    logger.info(f"✓ Found {image_count} images to process")
    
    if validation["index_exists"] and not args.force_rebuild:
        logger.warning("⚠️  Index already exists!")
        logger.info("   Use --force-rebuild to recreate the index.")
        response = input("   Continue anyway? (y/n): ").strip().lower()
        if response != 'y':
            logger.info("Aborted.")
            return
    
    # Build index
    try:
        logger.info("\n=== Starting Index Build ===")
        logger.info(f"Batch size: {args.batch_size}")
        logger.info(f"Force rebuild: {args.force_rebuild}\n")
        
        indexer = ImageIndexer()
        indexer.build_index(
            batch_size=args.batch_size,
            force_rebuild=args.force_rebuild
        )
        
        # Show final statistics
        stats = indexer.get_stats()
        logger.info("\n=== Index Build Complete ===")
        logger.info(f"✓ Indexed {stats['num_images']} images")
        logger.info(f"✓ Embedding dimension: {stats['embedding_dim']}")
        logger.info(f"✓ Total index size: {stats['total_size_mb']:.2f} MB")
        logger.info(f"\n✓ Index saved to: {PATHS.INDEX_DIR}")
        logger.info("\nYou can now run:")
        logger.info("  - python search_cli.py --query 'your search'")
        logger.info("  - streamlit run app.py")
        
    except KeyboardInterrupt:
        logger.warning("\n⚠️  Build interrupted by user")
    except Exception as e:
        logger.error(f"\n❌ Build failed: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
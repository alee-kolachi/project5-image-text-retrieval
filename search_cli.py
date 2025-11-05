"""
Command-line interface for multimodal search.
Test the retrieval system from terminal.

Usage:
    # Text search
    python search_cli.py --query "sunset beach"
    
    # Image search
    python search_cli.py --image path/to/image.jpg
    
    # Hybrid search
    python search_cli.py --query "modern architecture" --image reference.jpg --text-weight 0.7
    
    # Custom parameters
    python search_cli.py --query "cat" --top-k 20 --min-score 0.3
"""

import argparse
import logging
from pathlib import Path

from config import SEARCH
from src.retriever import MultimodalRetriever

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)


def format_results(results, show_metadata: bool = False):
    """Pretty print search results."""
    if not results:
        logger.info("No results found.")
        return
    
    logger.info(f"\n{'='*80}")
    logger.info(f"Found {len(results)} results:")
    logger.info(f"{'='*80}\n")
    
    for result in results:
        rank = result['rank']
        score = result['score']
        path = result['path']
        filename = Path(path).name
        
        logger.info(f"Rank {rank}: {filename}")
        logger.info(f"  Score: {score:.4f}")
        logger.info(f"  Path:  {path}")
        
        if show_metadata and 'metadata' in result:
            metadata = result['metadata']
            if metadata:
                logger.info(f"  Metadata:")
                for key, value in metadata.items():
                    if key not in ['filename', 'path']:
                        logger.info(f"    {key}: {value}")
        
        logger.info("")


def main():
    """Main CLI workflow."""
    parser = argparse.ArgumentParser(
        description="Multimodal Image Search CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --query "sunset beach"
  %(prog)s --image sample.jpg
  %(prog)s --query "modern art" --image reference.jpg --text-weight 0.6
        """
    )
    
    # Search query arguments
    parser.add_argument(
        "--query", "-q",
        type=str,
        help="Text search query"
    )
    parser.add_argument(
        "--image", "-i",
        type=str,
        help="Image file path for image-based search"
    )
    
    # Search parameters
    parser.add_argument(
        "--top-k", "-k",
        type=int,
        default=SEARCH.TOP_K,
        help=f"Number of results to return (default: {SEARCH.TOP_K})"
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=SEARCH.MIN_SIMILARITY_THRESHOLD,
        help=f"Minimum similarity score (default: {SEARCH.MIN_SIMILARITY_THRESHOLD})"
    )
    parser.add_argument(
        "--text-weight",
        type=float,
        default=0.5,
        help="Weight for text query in hybrid search (default: 0.5)"
    )
    
    # Display options
    parser.add_argument(
        "--show-metadata",
        action="store_true",
        help="Display image metadata in results"
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Show index statistics and exit"
    )
    
    args = parser.parse_args()
    
    # Initialize retriever
    try:
        logger.info("Loading retrieval system...")
        retriever = MultimodalRetriever()
        logger.info("✓ System ready\n")
    except Exception as e:
        logger.error(f"❌ Failed to initialize: {e}")
        logger.info("\nPlease run 'python embed_dataset.py' first to build the index.")
        return
    
    # Show stats if requested
    if args.stats:
        stats = retriever.get_index_stats()
        logger.info("=== Index Statistics ===")
        for key, value in stats.items():
            logger.info(f"{key}: {value}")
        return
    
    # Validate search query
    if not args.query and not args.image:
        logger.error("❌ Error: Please provide --query and/or --image")
        parser.print_help()
        return
    
    # Validate image path if provided
    if args.image and not Path(args.image).exists():
        logger.error(f"❌ Error: Image file not found: {args.image}")
        return
    
    # Perform search
    try:
        if args.query and args.image:
            # Hybrid search
            logger.info(f"🔍 Hybrid Search")
            logger.info(f"   Text: '{args.query}'")
            logger.info(f"   Image: {args.image}")
            logger.info(f"   Text weight: {args.text_weight}")
            
            results = retriever.search_hybrid(
                text_query=args.query,
                image_query=args.image,
                text_weight=args.text_weight,
                top_k=args.top_k,
                min_score=args.min_score
            )
        
        elif args.query:
            # Text search
            logger.info(f"🔍 Text Search: '{args.query}'")
            
            results = retriever.search_by_text(
                query=args.query,
                top_k=args.top_k,
                min_score=args.min_score
            )
        
        else:
            # Image search
            logger.info(f"🔍 Image Search: {args.image}")
            
            results = retriever.search_by_image(
                image=args.image,
                top_k=args.top_k,
                min_score=args.min_score
            )
        
        # Display results
        format_results(results, show_metadata=args.show_metadata)
    
    except KeyboardInterrupt:
        logger.info("\n\n⚠️  Search interrupted")
    except Exception as e:
        logger.error(f"\n❌ Search failed: {e}", exc_info=True)


if __name__ == "__main__":
    main()
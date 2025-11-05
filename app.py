"""
Streamlit web interface for multimodal image search.
Production-grade UI with text, image, and hybrid search capabilities.

Usage:
    streamlit run app.py
"""

import streamlit as st
from PIL import Image
from pathlib import Path
import io
from typing import Optional

from config import UI, SEARCH, PATHS, validate_setup, get_image_count
from src.retriever import MultimodalRetriever


# Page configuration
st.set_page_config(
    page_title=UI.PAGE_TITLE,
    page_icon=UI.PAGE_ICON,
    layout=UI.LAYOUT,
    initial_sidebar_state="expanded"
)


@st.cache_resource
def load_retriever():
    """Load retriever with caching for performance."""
    try:
        return MultimodalRetriever()
    except Exception as e:
        st.error(f"Failed to load retrieval system: {e}")
        st.info("Please run `python embed_dataset.py` first to build the index.")
        st.stop()


def display_image_grid(results, cols=UI.RESULTS_PER_ROW):
    """Display search results in a grid layout."""
    if not results:
        st.info("No results found. Try adjusting your search query or parameters.")
        return
    
    # Limit results to max display
    results = results[:UI.MAX_DISPLAY_RESULTS]
    
    # Create grid
    for i in range(0, len(results), cols):
        row_results = results[i:i + cols]
        columns = st.columns(cols)
        
        for col, result in zip(columns, row_results):
            with col:
                display_result_card(result)


def display_result_card(result):
    """Display individual result card."""
    try:
        # Load and display image
        img_path = Path(result['path'])
        if img_path.exists():
            img = Image.open(img_path)
            st.image(img, use_container_width=True)
        else:
            st.error(f"Image not found: {img_path.name}")
            return
        
        # Display metadata
        score = result['score']
        rank = result['rank']
        
        st.markdown(f"**Rank:** {rank} | **Score:** {score:.4f}")
        st.caption(f"📁 {img_path.name}")
        
        # Show metadata if available
        if 'metadata' in result and result['metadata']:
            with st.expander("Details"):
                metadata = result['metadata']
                for key, value in metadata.items():
                    if key not in ['filename', 'path']:
                        st.text(f"{key}: {value}")
    
    except Exception as e:
        st.error(f"Error displaying result: {e}")


def sidebar_controls():
    """Render sidebar controls."""
    st.sidebar.title("⚙️ Search Settings")
    
    # Search mode
    search_mode = st.sidebar.radio(
        "Search Mode",
        ["Text Search", "Image Search", "Hybrid Search"],
        help="Choose how to search the image database"
    )
    
    st.sidebar.divider()
    
    # Advanced parameters
    with st.sidebar.expander("Advanced Parameters", expanded=False):
        top_k = st.slider(
            "Number of Results",
            min_value=1,
            max_value=50,
            value=SEARCH.TOP_K,
            help="Maximum number of results to return"
        )
        
        min_score = st.slider(
            "Minimum Similarity",
            min_value=0.0,
            max_value=1.0,
            value=SEARCH.MIN_SIMILARITY_THRESHOLD,
            step=0.05,
            help="Filter out results below this score"
        )
        
        text_weight = None
        if search_mode == "Hybrid Search":
            text_weight = st.slider(
                "Text Weight",
                min_value=0.0,
                max_value=1.0,
                value=0.5,
                step=0.1,
                help="Balance between text and image similarity"
            )
    
    st.sidebar.divider()
    
    # System info
    with st.sidebar.expander("System Information"):
        validation = validate_setup()
        image_count = get_image_count()
        
        st.metric("Indexed Images", image_count)
        st.text(f"Index exists: {'✓' if validation['index_exists'] else '✗'}")
    
    return search_mode, top_k, min_score, text_weight


def main():
    """Main application."""
    
    # Header
    st.title(f"{UI.PAGE_ICON} {UI.PAGE_TITLE}")
    st.markdown("*Search images using natural language or visual similarity*")
    st.divider()
    
    # Load retriever
    retriever = load_retriever()
    
    # Sidebar controls
    search_mode, top_k, min_score, text_weight = sidebar_controls()
    
    # Main search interface
    text_query = None
    image_query = None
    
    if search_mode == "Text Search":
        st.subheader("🔤 Text Search")
        text_query = st.text_input(
            "Enter your search query",
            placeholder="e.g., sunset beach, modern architecture, red sports car...",
            help="Describe what you're looking for in natural language"
        )
    
    elif search_mode == "Image Search":
        st.subheader("🖼️ Image Search")
        uploaded_file = st.file_uploader(
            "Upload an image to find similar images",
            type=UI.ALLOWED_EXTENSIONS,
            help="Upload a reference image"
        )
        
        if uploaded_file:
            # Display uploaded image
            col1, col2, col3 = st.columns([1, 2, 1])
            with col2:
                img = Image.open(uploaded_file)
                st.image(img, caption="Query Image", use_container_width=True)
                image_query = img
    
    else:  # Hybrid Search
        st.subheader("🔀 Hybrid Search")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Text Query**")
            text_query = st.text_input(
                "Describe what you're looking for",
                placeholder="e.g., modern building",
                label_visibility="collapsed"
            )
        
        with col2:
            st.markdown("**Reference Image**")
            uploaded_file = st.file_uploader(
                "Upload reference image",
                type=UI.ALLOWED_EXTENSIONS,
                label_visibility="collapsed"
            )
            
            if uploaded_file:
                img = Image.open(uploaded_file)
                st.image(img, use_container_width=True)
                image_query = img
    
    # Search button
    search_button = st.button("🔍 Search", type="primary", use_container_width=True)
    
    # Perform search
    if search_button:
        if not text_query and not image_query:
            st.warning("Please provide a text query and/or upload an image.")
            return
        
        with st.spinner("Searching..."):
            try:
                # Execute appropriate search
                if search_mode == "Text Search" and text_query:
                    results = retriever.search_by_text(
                        query=text_query,
                        top_k=top_k,
                        min_score=min_score
                    )
                
                elif search_mode == "Image Search" and image_query:
                    results = retriever.search_by_image(
                        image=image_query,
                        top_k=top_k,
                        min_score=min_score
                    )
                
                elif search_mode == "Hybrid Search":
                    if not text_query and not image_query:
                        st.warning("Provide at least one query type for hybrid search.")
                        return
                    
                    results = retriever.search_hybrid(
                        text_query=text_query if text_query else None,
                        image_query=image_query if image_query else None,
                        text_weight=text_weight,
                        top_k=top_k,
                        min_score=min_score
                    )
                
                else:
                    st.error("Invalid search configuration.")
                    return
                
                # Display results
                st.divider()
                st.subheader(f"Results ({len(results)} found)")
                display_image_grid(results)
            
            except Exception as e:
                st.error(f"Search failed: {e}")
                st.exception(e)
    
    # Footer
    st.divider()
    st.caption("Built with CLIP • Powered by Streamlit")


if __name__ == "__main__":
    main()
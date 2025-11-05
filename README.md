# 🔍 Multimodal Image-Text Retrieval System

A production-grade semantic search engine that enables searching through image datasets using natural language queries, visual similarity, or a combination of both. Built with CLIP (Contrastive Language-Image Pre-training) for state-of-the-art multimodal understanding.

## ✨ Features

- **Text-to-Image Search**: Find images using natural language descriptions
- **Image-to-Image Search**: Discover visually similar images
- **Hybrid Search**: Combine text and image queries for refined results
- **Efficient Vector Indexing**: Fast similarity search across large datasets
- **Interactive Web UI**: User-friendly Streamlit interface
- **CLI Support**: Command-line interface for automation and testing
- **Production-Grade Code**: Modular architecture, proper error handling, and logging

## 🎯 Skills Covered

This project demonstrates key skills for multimodal AI applications:

- **Multimodal Embeddings**: Using CLIP to create unified vector representations
- **Vector Similarity Search**: Implementing cosine similarity and ranking algorithms
- **Hybrid Retrieval Strategies**: Combining text and image signals
- **Production ML Systems**: Proper code structure, error handling, and performance optimization
- **UI Development**: Building intuitive interfaces with Streamlit

## 📁 Project Structure

```
image-text-retrieval/
├── requirements.txt          # Python dependencies
├── config.py                 # Centralized configuration
├── README.md                 # Project documentation
├── data/
│   ├── images/              # Your image dataset (add images here)
│   └── metadata.json        # Optional image metadata
├── src/
│   ├── __init__.py          # Package initialization
│   ├── embedder.py          # CLIP model and embedding generation
│   ├── indexer.py           # Vector index building and management
│   └── retriever.py         # Search and ranking logic
├── embed_dataset.py         # Script to build search index
├── search_cli.py            # Command-line search interface
├── app.py                   # Streamlit web application
└── index/                   # Generated index files
    ├── embeddings.npy       # Vector embeddings
    ├── image_paths.pkl      # Image file paths
    └── metadata.pkl         # Cached metadata
```

## 🚀 Quick Start

### 1. Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Prepare Your Dataset

```bash
# Add your images to the data directory
mkdir -p data/images
# Copy 100-1000+ images to data/images/

# (Optional) Add metadata
# Edit data/metadata.json with image descriptions and tags
```

### 3. Build the Index

```bash
# Generate embeddings and build search index
python embed_dataset.py

# Options:
python embed_dataset.py --batch-size 64 --force-rebuild
```

This process will:
- Scan all images in `data/images/`
- Generate CLIP embeddings for each image
- Build an efficient vector index
- Save everything to the `index/` directory

**Expected time**: ~30 seconds per 100 images (depends on hardware)

### 4. Search Your Images

#### Option A: Web Interface (Recommended)

```bash
streamlit run app.py
```

Then open http://localhost:8501 in your browser.

#### Option B: Command Line

```bash
# Text search
python search_cli.py --query "sunset beach"

# Image search
python search_cli.py --image path/to/reference.jpg

# Hybrid search
python search_cli.py --query "modern architecture" --image reference.jpg --text-weight 0.7

# Custom parameters
python search_cli.py --query "red car" --top-k 20 --min-score 0.3
```

## 🎮 Usage Examples

### Text Search
```python
from src.retriever import MultimodalRetriever

retriever = MultimodalRetriever()
results = retriever.search_by_text("sunset over mountains", top_k=10)

for result in results:
    print(f"{result['rank']}. {result['path']} (score: {result['score']:.4f})")
```

### Image Search
```python
results = retriever.search_by_image("query_image.jpg", top_k=5)
```

### Hybrid Search
```python
results = retriever.search_hybrid(
    text_query="modern building",
    image_query="reference.jpg",
    text_weight=0.6,  # 60% text, 40% image
    top_k=10
)
```

## ⚙️ Configuration

Edit `config.py` to customize:

### Model Settings
```python
MODEL_NAME = "openai/clip-vit-base-patch32"  # CLIP model
DEVICE = "cuda"  # or "cpu"
EMBEDDING_DIM = 512
```

### Search Parameters
```python
TOP_K = 10  # Default number of results
SIMILARITY_METRIC = "cosine"  # or "euclidean"
MIN_SIMILARITY_THRESHOLD = 0.1
```

### UI Settings
```python
RESULTS_PER_ROW = 3
MAX_DISPLAY_RESULTS = 20
THUMBNAIL_SIZE = (300, 300)
```

## 📊 Performance Optimization

### For Large Datasets (10K+ images)

1. **Use GPU acceleration**:
   ```python
   # In config.py
   DEVICE = "cuda"
   ```

2. **Increase batch size**:
   ```bash
   python embed_dataset.py --batch-size 128
   ```

3. **Consider using FAISS for very large datasets**:
   ```python
   # Optional: Add FAISS indexing for faster search
   # See src/indexer.py for implementation hints
   ```

### Memory Usage

- **RAM**: ~100 MB per 1000 images (for embeddings)
- **VRAM**: ~500 MB (CLIP model on GPU)
- **Storage**: ~0.5 KB per image (embeddings only)

## 🔧 Advanced Features

### Adding New Images

```bash
# Add images to data/images/
# Then rebuild or update index
python embed_dataset.py  # Will detect existing index
```

### Custom Metadata

Edit `data/metadata.json`:
```json
{
  "image1.jpg": {
    "description": "Description of image",
    "tags": ["tag1", "tag2"],
    "category": "landscape",
    "custom_field": "any value"
  }
}
```

### Programmatic Usage

```python
from src import CLIPEmbedder, ImageIndexer, MultimodalRetriever

# Build custom workflow
embedder = CLIPEmbedder(model_name="custom/model")
indexer = ImageIndexer(embedder)
indexer.build_index()

retriever = MultimodalRetriever(embedder, indexer)
results = retriever.search("query")
```

## 🧪 Testing

```bash
# Test configuration
python config.py

# Test embedder
python src/embedder.py

# Test indexer
python src/indexer.py

# Test retriever
python src/retriever.py

# Full system test
python search_cli.py --query "test" --stats
```

## 📈 Evaluation Metrics

The system uses cosine similarity (default) or Euclidean distance:

- **Score Range**: 0.0 to 1.0 (cosine) or negative distance (euclidean)
- **Good Match**: > 0.3 for cosine similarity
- **Excellent Match**: > 0.5 for cosine similarity

## 🛠️ Troubleshooting

### "No index found" error
```bash
# Run the embedding script first
python embed_dataset.py
```

### Out of memory
```bash
# Reduce batch size
python embed_dataset.py --batch-size 16
```

### Slow search
- Ensure index is properly built
- Consider using GPU if available
- Check dataset size (>50K images may need FAISS)

### Poor results
- Try different search modes (text/image/hybrid)
- Adjust `min_score` threshold
- Use more descriptive text queries
- Verify image quality and relevance

## 🎓 Learning Path

This project covers essential skills for:

1. **Multimodal AI Jobs**: CLIP embeddings, cross-modal retrieval
2. **ML Engineering**: Production code, modular architecture
3. **Vector Search**: Similarity metrics, indexing strategies
4. **Full-Stack ML**: CLI, web UI, deployment-ready code

**Next Steps**:
- Implement FAISS for faster search
- Add image preprocessing and augmentation
- Deploy to cloud (Streamlit Cloud, AWS, GCP)
- Add user authentication and result caching
- Implement feedback loops for result relevance

## 📚 References

- [CLIP Paper](https://arxiv.org/abs/2103.00020)
- [OpenAI CLIP](https://github.com/openai/CLIP)
- [Transformers Documentation](https://huggingface.co/docs/transformers)
- [Streamlit Documentation](https://docs.streamlit.io)

## 📝 License

This project is for educational purposes. Please respect image copyrights and CLIP model licenses.

## 🤝 Contributing

This is a learning project. Feel free to:
- Experiment with different models
- Add new features (e.g., filters, faceted search)
- Improve performance optimizations
- Enhance the UI/UX

---

**Built as part of a 10-project multimodal & agentic AI learning series** 🚀

**Project 5/10**: Image + Text Retrieval System
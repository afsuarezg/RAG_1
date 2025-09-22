# RAG System - Retrieval-Augmented Generation

A comprehensive RAG (Retrieval-Augmented Generation) system that allows you to upload documents, create embeddings, and ask questions using AI-powered responses.

## Features

- **Document Processing**: Support for multiple file formats (PDF, TXT, DOCX, HTML, MD)
- **Vector Storage**: ChromaDB-based vector database for efficient similarity search
- **Embeddings**: Support for both OpenAI embeddings and sentence-transformers
- **Retrieval**: Advanced document retrieval with reranking
- **Generation**: OpenAI GPT integration for response generation
- **Web Interface**: Streamlit-based web application
- **Source Citations**: Automatic source attribution in responses

## Installation

1. Clone or download this repository
2. Install required dependencies:

```bash
pip install -r requirements.txt
```

3. Set up your OpenAI API key (optional, for response generation):

```bash
export OPENAI_API_KEY="your-api-key-here"
```

## Quick Start

### 1. Basic Usage

```python
from rag_system import RAGSystem

# Initialize the RAG system
rag = RAGSystem()

# Add documents
rag.add_documents("path/to/your/documents")

# Ask questions
response = rag.query("What is artificial intelligence?")
print(response['answer'])
```

### 2. Web Interface

Run the Streamlit web application:

```bash
streamlit run streamlit_app.py
```

Then open your browser to `http://localhost:8501`

### 3. Example Usage

Run the example script:

```bash
python example_usage.py
```

## Configuration

Edit `config.py` to customize:

- **Chunk size and overlap** for document processing
- **Vector database settings**
- **Retrieval parameters** (top-k, similarity threshold)
- **Generation settings** (model, temperature, max tokens)
- **Supported file types**

## Components

### Document Processor (`document_processor.py`)
- Loads documents from various formats
- Chunks text with configurable size and overlap
- Handles metadata extraction

### Vector Store (`vector_store.py`)
- Manages ChromaDB vector database
- Generates embeddings using OpenAI or sentence-transformers
- Handles similarity search and document storage

### Retriever (`retriever.py`)
- Implements document retrieval with reranking
- Combines vector similarity with keyword matching
- Provides context formatting for generation

### Generator (`generator.py`)
- Integrates with OpenAI GPT models
- Generates responses with source citations
- Supports streaming and summarization

### RAG System (`rag_system.py`)
- Main orchestrator that combines all components
- Provides high-level API for document Q&A
- Handles system state and configuration

## Usage Examples

### Adding Documents

```python
# Add single document
rag.add_documents("document.pdf")

# Add multiple documents
rag.add_documents(["doc1.pdf", "doc2.txt", "doc3.docx"])

# Add entire directory
rag.add_documents("documents_folder/")
```

### Querying the System

```python
# Basic query
response = rag.query("What is machine learning?")

# Query with custom parameters
response = rag.query(
    question="Explain deep learning",
    top_k=5,
    similarity_threshold=0.7,
    include_sources=True
)

print(response['answer'])
print(f"Sources: {response['sources']}")
```

### Document Search

```python
# Search without generation
docs = rag.search_documents("neural networks", top_k=3)
for doc in docs:
    print(f"Similarity: {doc['similarity']:.3f}")
    print(f"Text: {doc['text'][:100]}...")
```

### Summarization

```python
# Summarize documents
summary = rag.summarize_documents("artificial intelligence")
print(summary)
```

## API Reference

### RAGSystem Class

#### `__init__(vector_db_path, collection_name, use_openai_embeddings, openai_api_key)`
Initialize the RAG system.

#### `add_documents(documents, metadata=None)`
Add documents to the system.

#### `query(question, top_k=5, similarity_threshold=0.7, include_sources=True, system_prompt=None)`
Query the system and get a response.

#### `search_documents(query, top_k=5)`
Search documents without generating a response.

#### `summarize_documents(query=None, top_k=10)`
Summarize documents in the system.

#### `get_system_info()`
Get information about the system state.

#### `clear_database()`
Clear all documents from the system.

## File Structure

```
rag-system/
├── config.py              # Configuration settings
├── document_processor.py  # Document loading and chunking
├── vector_store.py        # Vector database operations
├── retriever.py          # Document retrieval
├── generator.py          # Response generation
├── rag_system.py         # Main RAG system
├── example_usage.py      # Usage examples
├── streamlit_app.py      # Web interface
├── requirements.txt      # Dependencies
└── README.md            # This file
```

## Dependencies

- **openai**: OpenAI API integration
- **langchain**: LangChain framework
- **chromadb**: Vector database
- **sentence-transformers**: Embedding models
- **streamlit**: Web interface
- **pypdf2**: PDF processing
- **python-docx**: DOCX processing
- **beautifulsoup4**: HTML processing

## Troubleshooting

### Common Issues

1. **OpenAI API Key Error**: Make sure to set your API key in environment variables or config
2. **ChromaDB Issues**: Ensure the vector database directory is writable
3. **Memory Issues**: Reduce chunk size or use smaller embedding models
4. **File Format Issues**: Check that your documents are in supported formats

### Performance Tips

1. Use sentence-transformers for embeddings if you don't need OpenAI's quality
2. Adjust chunk size based on your document types
3. Use appropriate similarity thresholds for your use case
4. Consider using GPU acceleration for large document collections

## License

This project is open source and available under the MIT License.

## Contributing

Contributions are welcome! Please feel free to submit issues, feature requests, or pull requests.

## Support

For questions and support, please open an issue in the repository.


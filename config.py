"""
Configuration settings for the RAG system
"""
import os
from dotenv import load_dotenv
from typing import Dict, Any

# Load environment variables from a .env file if present
load_dotenv()

# OpenAI Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = "gpt-3.5-turbo"
EMBEDDING_MODEL = "text-embedding-ada-002"

# Vector Database Configuration
VECTOR_DB_PATH = "./vector_db"
COLLECTION_NAME = "documents"

# Document Processing Configuration
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
MAX_CHUNKS_PER_DOCUMENT = 100

# Retrieval Configuration
TOP_K_RESULTS = 5
SIMILARITY_THRESHOLD = 0.7

# Generation Configuration
MAX_TOKENS = 1000
TEMPERATURE = 0.7

# Supported file types
SUPPORTED_EXTENSIONS = ['.pdf', '.txt', '.docx', '.html', '.md']

# Default system prompt
DEFAULT_SYSTEM_PROMPT = """You are a helpful assistant that answers questions based on the provided context. 
Use the following pieces of context to answer the user's question. If you cannot find the answer in the context, 
say so clearly and ask for more specific information.

Context:
{context}

Question: {question}

Answer:"""


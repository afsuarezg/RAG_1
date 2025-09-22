"""
Vector store module for the RAG system
Handles embedding generation and vector database operations
"""
import os
import json
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import openai
from config import (
    VECTOR_DB_PATH, COLLECTION_NAME, OPENAI_API_KEY, 
    EMBEDDING_MODEL, TOP_K_RESULTS, SIMILARITY_THRESHOLD
)


class VectorStore:
    """Handles vector storage and retrieval using ChromaDB"""
    
    def __init__(self, 
                 db_path: str = VECTOR_DB_PATH,
                 collection_name: str = COLLECTION_NAME,
                 embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
                 use_openai: bool = False):
        """
        Initialize vector store
        
        Args:
            db_path: Path to store the vector database
            collection_name: Name of the collection
            embedding_model: Model name for embeddings
            use_openai: Whether to use OpenAI embeddings (requires API key)
        """
        self.db_path = db_path
        self.collection_name = collection_name
        self.use_openai = use_openai
        
        # Initialize embedding model
        if use_openai:
            if not OPENAI_API_KEY:
                raise ValueError("OpenAI API key is required for OpenAI embeddings")
            openai.api_key = OPENAI_API_KEY
            self.embedding_model = None
        else:
            self.embedding_model = SentenceTransformer(embedding_model)
        
        # Initialize ChromaDB
        os.makedirs(db_path, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=db_path,
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Get or create collection
        try:
            self.collection = self.client.get_collection(collection_name)
        except:
            self.collection = self.client.create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"}
            )
    
    def _get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for texts"""
        if self.use_openai:
            return self._get_openai_embeddings(texts)
        else:
            return self._get_sentence_transformer_embeddings(texts)
    
    def _get_openai_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Get embeddings using OpenAI API"""
        try:
            response = openai.embeddings.create(
                model=EMBEDDING_MODEL,
                input=texts
            )
            return [data.embedding for data in response.data]
        except Exception as e:
            print(f"Error getting OpenAI embeddings: {e}")
            raise
    
    def _get_sentence_transformer_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Get embeddings using sentence transformers"""
        try:
            embeddings = self.embedding_model.encode(texts, convert_to_tensor=False)
            return embeddings.tolist()
        except Exception as e:
            print(f"Error getting sentence transformer embeddings: {e}")
            raise
    
    def add_documents(self, documents: List[Dict[str, Any]]) -> None:
        """Add documents to the vector store"""
        if not documents:
            return
        
        texts = [doc['text'] for doc in documents]
        embeddings = self._get_embeddings(texts)
        
        # Prepare data for ChromaDB
        ids = [f"doc_{i}" for i in range(len(documents))]
        metadatas = [doc.get('metadata', {}) for doc in documents]
        
        # Add chunk_id to metadata
        for i, metadata in enumerate(metadatas):
            metadata['chunk_id'] = documents[i].get('chunk_id', i)
        
        try:
            self.collection.add(
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
                ids=ids
            )
            print(f"Added {len(documents)} documents to vector store")
        except Exception as e:
            print(f"Error adding documents to vector store: {e}")
            raise
    
    def search(self, 
               query: str, 
               top_k: int = TOP_K_RESULTS,
               similarity_threshold: float = SIMILARITY_THRESHOLD,
               filter_metadata: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Search for similar documents
        
        Args:
            query: Search query
            top_k: Number of results to return
            similarity_threshold: Minimum similarity score
            filter_metadata: Optional metadata filters
            
        Returns:
            List of similar documents with scores
        """
        try:
            # Get query embedding
            query_embedding = self._get_embeddings([query])[0]
            
            # Search in ChromaDB
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=filter_metadata
            )
            
            # Process results
            similar_docs = []
            if results['documents'] and results['documents'][0]:
                for i, (doc, metadata, distance) in enumerate(zip(
                    results['documents'][0],
                    results['metadatas'][0],
                    results['distances'][0]
                )):
                    # Convert distance to similarity score (ChromaDB uses cosine distance)
                    similarity = 1 - distance
                    
                    if similarity >= similarity_threshold:
                        similar_docs.append({
                            'text': doc,
                            'metadata': metadata,
                            'similarity': similarity,
                            'rank': i + 1
                        })
            
            return similar_docs
            
        except Exception as e:
            print(f"Error searching vector store: {e}")
            return []
    
    def get_collection_info(self) -> Dict[str, Any]:
        """Get information about the collection"""
        try:
            count = self.collection.count()
            return {
                'collection_name': self.collection_name,
                'document_count': count,
                'embedding_model': 'OpenAI' if self.use_openai else 'SentenceTransformer'
            }
        except Exception as e:
            print(f"Error getting collection info: {e}")
            return {}
    
    def delete_collection(self) -> None:
        """Delete the entire collection"""
        try:
            self.client.delete_collection(self.collection_name)
            print(f"Deleted collection: {self.collection_name}")
        except Exception as e:
            print(f"Error deleting collection: {e}")
    
    def clear_collection(self) -> None:
        """Clear all documents from the collection"""
        try:
            # Get all document IDs
            results = self.collection.get()
            if results['ids']:
                self.collection.delete(ids=results['ids'])
                print(f"Cleared {len(results['ids'])} documents from collection")
        except Exception as e:
            print(f"Error clearing collection: {e}")
    
    def update_document(self, doc_id: str, text: str, metadata: Dict[str, Any]) -> None:
        """Update a specific document"""
        try:
            embedding = self._get_embeddings([text])[0]
            self.collection.update(
                ids=[doc_id],
                embeddings=[embedding],
                documents=[text],
                metadatas=[metadata]
            )
            print(f"Updated document: {doc_id}")
        except Exception as e:
            print(f"Error updating document: {e}")
    
    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """Get a specific document by ID"""
        try:
            results = self.collection.get(ids=[doc_id])
            if results['documents'] and results['documents'][0]:
                return {
                    'text': results['documents'][0][0],
                    'metadata': results['metadatas'][0][0]
                }
            return None
        except Exception as e:
            print(f"Error getting document: {e}")
            return None


"""
Main RAG (Retrieval-Augmented Generation) system
Integrates document processing, vector storage, retrieval, and generation
"""
import os
from typing import List, Dict, Any, Optional, Union
from pathlib import Path

from document_processor import DocumentProcessor
from vector_store import VectorStore
from retriever import DocumentRetriever
from generator import ResponseGenerator
from config import (
    VECTOR_DB_PATH, COLLECTION_NAME, OPENAI_API_KEY, 
    TOP_K_RESULTS, SIMILARITY_THRESHOLD, MAX_CHUNKS_PER_DOCUMENT
)


class RAGSystem:
    """Main RAG system that orchestrates all components"""
    
    def __init__(self, 
                 vector_db_path: str = VECTOR_DB_PATH,
                 collection_name: str = COLLECTION_NAME,
                 use_openai_embeddings: bool = False,
                 openai_api_key: str = OPENAI_API_KEY):
        """
        Initialize the RAG system
        
        Args:
            vector_db_path: Path to vector database
            collection_name: Name of the collection
            use_openai_embeddings: Whether to use OpenAI embeddings
            openai_api_key: OpenAI API key
        """
        # Initialize components
        self.document_processor = DocumentProcessor()
        self.vector_store = VectorStore(
            db_path=vector_db_path,
            collection_name=collection_name,
            use_openai=use_openai_embeddings
        )
        self.retriever = DocumentRetriever(self.vector_store)
        self.generator = ResponseGenerator(api_key=openai_api_key)
        
        # System state
        self.is_initialized = False
        self.document_count = 0
    
    def add_documents(self, 
                     documents: Union[str, List[str], Path], 
                     metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Add documents to the RAG system
        
        Args:
            documents: Single document path, list of paths, or directory path
            metadata: Optional metadata to add to documents
            
        Returns:
            Processing results
        """
        results = {
            'success': True,
            'documents_processed': 0,
            'chunks_created': 0,
            'errors': []
        }
        
        try:
            # Handle different input types
            if isinstance(documents, (str, Path)):
                documents = [str(documents)]
            
            all_chunks = []
            
            for doc_path in documents:
                try:
                    if os.path.isdir(doc_path):
                        # Process directory
                        chunks = self.document_processor.process_directory(doc_path)
                    else:
                        # Process single file
                        chunks = self.document_processor.process_document(doc_path, metadata)
                    
                    all_chunks.extend(chunks)
                    results['documents_processed'] += 1
                    
                except Exception as e:
                    error_msg = f"Error processing {doc_path}: {str(e)}"
                    results['errors'].append(error_msg)
                    print(error_msg)
            
            # Limit chunks per document if specified
            if MAX_CHUNKS_PER_DOCUMENT and all_chunks:
                # Group chunks by document
                doc_chunks = {}
                for chunk in all_chunks:
                    file_path = chunk['metadata'].get('file_path', 'unknown')
                    if file_path not in doc_chunks:
                        doc_chunks[file_path] = []
                    doc_chunks[file_path].append(chunk)
                
                # Limit chunks per document
                limited_chunks = []
                for file_path, chunks in doc_chunks.items():
                    limited_chunks.extend(chunks[:MAX_CHUNKS_PER_DOCUMENT])
                
                all_chunks = limited_chunks
            
            # Add chunks to vector store
            if all_chunks:
                self.vector_store.add_documents(all_chunks)
                results['chunks_created'] = len(all_chunks)
                self.document_count += results['documents_processed']
                self.is_initialized = True
            
        except Exception as e:
            results['success'] = False
            results['errors'].append(f"System error: {str(e)}")
            print(f"Error adding documents: {e}")
        
        return results
    
    def query(self, 
              question: str, 
              top_k: int = TOP_K_RESULTS,
              similarity_threshold: float = SIMILARITY_THRESHOLD,
              include_sources: bool = True,
              system_prompt: Optional[str] = None) -> Dict[str, Any]:
        """
        Query the RAG system
        
        Args:
            question: User question
            top_k: Number of documents to retrieve
            similarity_threshold: Minimum similarity threshold
            include_sources: Whether to include source information
            system_prompt: Custom system prompt
            
        Returns:
            Response with answer and metadata
        """
        if not self.is_initialized:
            return {
                'answer': "RAG system not initialized. Please add documents first.",
                'sources': [],
                'error': 'System not initialized'
            }
        
        try:
            # Retrieve relevant documents
            retrieved_docs = self.retriever.retrieve(
                query=question,
                top_k=top_k,
                similarity_threshold=similarity_threshold
            )
            
            if not retrieved_docs:
                return {
                    'answer': "I couldn't find any relevant information to answer your question.",
                    'sources': [],
                    'retrieval_info': {
                        'documents_found': 0,
                        'query': question
                    }
                }
            
            # Generate response
            if include_sources:
                response_data = self.generator.generate_with_sources(
                    query=question,
                    retrieved_docs=retrieved_docs,
                    system_prompt=system_prompt
                )
            else:
                context = self.retriever.get_context(question, top_k=top_k)
                response_data = self.generator.generate_response(
                    query=question,
                    context=context,
                    system_prompt=system_prompt
                )
                response_data['sources'] = []
            
            # Add retrieval information
            response_data['retrieval_info'] = {
                'documents_found': len(retrieved_docs),
                'query': question,
                'top_similarity': max([doc.get('similarity', 0) for doc in retrieved_docs]),
                'average_similarity': sum([doc.get('similarity', 0) for doc in retrieved_docs]) / len(retrieved_docs)
            }
            
            return response_data
            
        except Exception as e:
            return {
                'answer': f"Error processing query: {str(e)}",
                'sources': [],
                'error': str(e)
            }
    
    def get_system_info(self) -> Dict[str, Any]:
        """Get information about the RAG system"""
        vector_info = self.vector_store.get_collection_info()
        
        return {
            'is_initialized': self.is_initialized,
            'document_count': self.document_count,
            'vector_store': vector_info,
            'components': {
                'document_processor': 'Active',
                'vector_store': 'Active',
                'retriever': 'Active',
                'generator': 'Active'
            }
        }
    
    def clear_database(self) -> bool:
        """Clear all documents from the system"""
        try:
            self.vector_store.clear_collection()
            self.document_count = 0
            self.is_initialized = False
            return True
        except Exception as e:
            print(f"Error clearing database: {e}")
            return False
    
    def search_documents(self, 
                        query: str, 
                        top_k: int = TOP_K_RESULTS) -> List[Dict[str, Any]]:
        """
        Search documents without generating a response
        
        Args:
            query: Search query
            top_k: Number of results to return
            
        Returns:
            List of relevant documents
        """
        return self.retriever.retrieve(query, top_k=top_k)
    
    def summarize_documents(self, 
                           query: Optional[str] = None,
                           top_k: int = 10) -> str:
        """
        Summarize documents in the system
        
        Args:
            query: Optional query to focus the summary
            top_k: Number of documents to include in summary
            
        Returns:
            Document summary
        """
        if query:
            # Get relevant documents
            retrieved_docs = self.retriever.retrieve(query, top_k=top_k)
        else:
            # Get random documents (this is a simplified approach)
            # In a real implementation, you might want to get all documents
            retrieved_docs = []
        
        if not retrieved_docs:
            return "No documents available for summarization."
        
        return self.generator.summarize_documents(retrieved_docs)
    
    def export_documents(self, output_file: str) -> bool:
        """
        Export all documents from the system
        
        Args:
            output_file: Path to output file
            
        Returns:
            Success status
        """
        try:
            # Get all documents from vector store
            results = self.vector_store.collection.get()
            
            if not results['documents']:
                print("No documents to export")
                return False
            
            # Prepare export data
            export_data = []
            for i, (doc, metadata) in enumerate(zip(results['documents'][0], results['metadatas'][0])):
                export_data.append({
                    'id': results['ids'][i],
                    'text': doc,
                    'metadata': metadata
                })
            
            # Write to file
            import json
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(export_data, f, indent=2, ensure_ascii=False)
            
            print(f"Exported {len(export_data)} documents to {output_file}")
            return True
            
        except Exception as e:
            print(f"Error exporting documents: {e}")
            return False


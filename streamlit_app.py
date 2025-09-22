"""
Streamlit web application for the RAG system
Provides a user-friendly interface for document Q&A
"""
import streamlit as st
import os
from pathlib import Path
from rag_system import RAGSystem
from config import OPENAI_API_KEY


def initialize_session_state():
    """Initialize session state variables"""
    if 'rag_system' not in st.session_state:
        st.session_state.rag_system = None
    if 'documents_loaded' not in st.session_state:
        st.session_state.documents_loaded = False
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []


def main():
    """Main Streamlit application"""
    st.set_page_config(
        page_title="RAG System - Document Q&A",
        page_icon="🤖",
        layout="wide"
    )
    
    initialize_session_state()
    
    st.title("🤖 RAG System - Document Q&A")
    st.markdown("Upload documents and ask questions using Retrieval-Augmented Generation")
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("Configuration")
        
        # API Key input
        api_key = st.text_input(
            "OpenAI API Key",
            value=OPENAI_API_KEY or "",
            type="password",
            help="Enter your OpenAI API key for response generation"
        )
        
        # Embedding model selection
        use_openai_embeddings = st.checkbox(
            "Use OpenAI Embeddings",
            value=False,
            help="Use OpenAI embeddings instead of sentence-transformers"
        )
        
        # Initialize RAG system
        if st.button("Initialize RAG System"):
            try:
                st.session_state.rag_system = RAGSystem(
                    use_openai_embeddings=use_openai_embeddings,
                    openai_api_key=api_key
                )
                st.success("RAG system initialized!")
            except Exception as e:
                st.error(f"Error initializing RAG system: {e}")
    
    # Main content area
    if st.session_state.rag_system is None:
        st.warning("Please initialize the RAG system using the sidebar.")
        return
    
    # Document upload section
    st.header("📄 Document Upload")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        uploaded_files = st.file_uploader(
            "Upload documents",
            type=['txt', 'pdf', 'docx', 'html', 'md'],
            accept_multiple_files=True,
            help="Supported formats: TXT, PDF, DOCX, HTML, MD"
        )
    
    with col2:
        if st.button("Process Documents", disabled=not uploaded_files):
            if uploaded_files:
                # Create temporary directory for uploaded files
                temp_dir = Path("temp_uploads")
                temp_dir.mkdir(exist_ok=True)
                
                # Save uploaded files
                file_paths = []
                for uploaded_file in uploaded_files:
                    file_path = temp_dir / uploaded_file.name
                    with open(file_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    file_paths.append(str(file_path))
                
                # Process documents
                with st.spinner("Processing documents..."):
                    results = st.session_state.rag_system.add_documents(file_paths)
                
                if results['success']:
                    st.success(f"Processed {results['documents_processed']} documents, created {results['chunks_created']} chunks")
                    st.session_state.documents_loaded = True
                else:
                    st.error(f"Error processing documents: {results['errors']}")
                
                # Clean up temporary files
                import shutil
                shutil.rmtree(temp_dir, ignore_errors=True)
    
    # System information
    if st.session_state.documents_loaded:
        st.header("ℹ️ System Information")
        info = st.session_state.rag_system.get_system_info()
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Documents", info['document_count'])
        with col2:
            st.metric("Vector Store", info['vector_store']['document_count'])
        with col3:
            st.metric("Status", "Ready" if info['is_initialized'] else "Not Ready")
    
    # Chat interface
    if st.session_state.documents_loaded:
        st.header("💬 Ask Questions")
        
        # Chat input
        user_question = st.text_input(
            "Enter your question:",
            placeholder="What is artificial intelligence?",
            key="user_input"
        )
        
        col1, col2, col3 = st.columns([1, 1, 2])
        with col1:
            ask_button = st.button("Ask", type="primary")
        with col2:
            clear_button = st.button("Clear Chat")
        
        if clear_button:
            st.session_state.chat_history = []
            st.rerun()
        
        # Process question
        if ask_button and user_question:
            with st.spinner("Searching and generating response..."):
                response = st.session_state.rag_system.query(
                    user_question,
                    include_sources=True
                )
            
            # Add to chat history
            st.session_state.chat_history.append({
                'question': user_question,
                'answer': response['answer'],
                'sources': response.get('sources', []),
                'retrieval_info': response.get('retrieval_info', {})
            })
        
        # Display chat history
        if st.session_state.chat_history:
            st.subheader("Chat History")
            
            for i, chat in enumerate(reversed(st.session_state.chat_history)):
                with st.expander(f"Q: {chat['question']}", expanded=(i == 0)):
                    st.write("**Answer:**")
                    st.write(chat['answer'])
                    
                    if chat['sources']:
                        st.write("**Sources:**")
                        for j, source in enumerate(chat['sources'][:3]):  # Show top 3 sources
                            st.write(f"{j+1}. {source['source']} (similarity: {source['similarity']:.3f})")
                    
                    if chat['retrieval_info']:
                        st.write("**Retrieval Info:**")
                        st.write(f"- Documents found: {chat['retrieval_info']['documents_found']}")
                        st.write(f"- Top similarity: {chat['retrieval_info']['top_similarity']:.3f}")
    
    # Document search section
    if st.session_state.documents_loaded:
        st.header("🔍 Document Search")
        
        search_query = st.text_input(
            "Search documents:",
            placeholder="Search for specific information...",
            key="search_input"
        )
        
        if st.button("Search") and search_query:
            with st.spinner("Searching documents..."):
                results = st.session_state.rag_system.search_documents(search_query, top_k=5)
            
            if results:
                st.write(f"Found {len(results)} relevant documents:")
                
                for i, doc in enumerate(results):
                    with st.expander(f"Document {i+1}: {doc['metadata'].get('file_name', 'Unknown')} (similarity: {doc['similarity']:.3f})"):
                        st.write(doc['text'])
                        st.write(f"**Metadata:** {doc['metadata']}")
            else:
                st.write("No relevant documents found.")
    
    # Footer
    st.markdown("---")
    st.markdown("Built with Streamlit and the RAG System")


if __name__ == "__main__":
    main()


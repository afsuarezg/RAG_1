"""
Simple test script for the RAG system
"""
import os
import tempfile
from pathlib import Path
from rag_system import RAGSystem


def test_document_processing():
    """Test document processing functionality"""
    print("Testing document processing...")
    
    # Create test documents
    test_dir = Path("test_docs")
    test_dir.mkdir(exist_ok=True)
    
    # Create sample text file
    with open(test_dir / "test.txt", "w") as f:
        f.write("This is a test document about artificial intelligence. AI is a fascinating field of computer science.")
    
    # Initialize RAG system
    rag = RAGSystem()
    
    # Test document processing
    results = rag.add_documents(str(test_dir))
    
    assert results['success'], "Document processing should succeed"
    assert results['documents_processed'] > 0, "Should process at least one document"
    assert results['chunks_created'] > 0, "Should create at least one chunk"
    
    print("✓ Document processing test passed")
    
    # Clean up
    import shutil
    shutil.rmtree(test_dir, ignore_errors=True)
    
    return rag


def test_retrieval():
    """Test retrieval functionality"""
    print("Testing retrieval...")
    
    rag = test_document_processing()
    
    # Test search
    results = rag.search_documents("artificial intelligence", top_k=3)
    
    assert len(results) > 0, "Should find relevant documents"
    assert all('similarity' in result for result in results), "Results should have similarity scores"
    
    print("✓ Retrieval test passed")
    
    return rag


def test_system_info():
    """Test system information"""
    print("Testing system info...")
    
    rag = test_retrieval()
    
    info = rag.get_system_info()
    
    assert info['is_initialized'], "System should be initialized"
    assert info['document_count'] > 0, "Should have processed documents"
    assert 'vector_store' in info, "Should have vector store info"
    
    print("✓ System info test passed")


def test_without_openai():
    """Test system without OpenAI (retrieval only)"""
    print("Testing without OpenAI...")
    
    rag = test_document_processing()
    
    # Test query without OpenAI (should work for retrieval)
    response = rag.query("What is AI?")
    
    # Should return an error message about OpenAI
    assert 'answer' in response, "Should have an answer field"
    
    print("✓ No OpenAI test passed")


def main():
    """Run all tests"""
    print("RAG System Tests")
    print("=" * 30)
    
    try:
        test_document_processing()
        test_retrieval()
        test_system_info()
        test_without_openai()
        
        print("\n✅ All tests passed!")
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        raise


if __name__ == "__main__":
    main()


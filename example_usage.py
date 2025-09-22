"""
Example usage of the RAG system
Demonstrates how to use the RAG system for document Q&A
"""
import os
from rag_system import RAGSystem
from config import OPENAI_API_KEY


def main():
    """Main example function"""
    print("RAG System Example Usage")
    print("=" * 50)
    
    # Check if OpenAI API key is set
    if not OPENAI_API_KEY:
        print("Warning: OpenAI API key not found. Please set OPENAI_API_KEY environment variable.")
        print("You can still test document processing and retrieval without generation.")
    
    # Initialize RAG system
    print("\n1. Initializing RAG System...")
    rag = RAGSystem(use_openai_embeddings=True)  # Use sentence-transformers for embeddings
    
    # Create sample documents
    print("\n2. Creating sample documents...")
    create_sample_documents()
    
    # Add documents to the system
    print("\n3. Adding documents to the system...")
    results = rag.add_documents("sample_docs")
    
    print(f"Documents processed: {results['documents_processed']}")
    print(f"Chunks created: {results['chunks_created']}")
    if results['errors']:
        print(f"Errors: {results['errors']}")
    
    # Get system info
    print("\n4. System Information:")
    info = rag.get_system_info()
    print(f"Initialized: {info['is_initialized']}")
    print(f"Document count: {info['document_count']}")
    print(f"Vector store info: {info['vector_store']}")
    
    # Test queries
    print("\n5. Testing queries...")
    test_queries = [
        "What is artificial intelligence?",
        "How does machine learning work?",
        "What are the benefits of using AI?",
        "Tell me about deep learning",
        "What is the difference between AI and ML?"
    ]
    
    for query in test_queries:
        print(f"\nQuery: {query}")
        print("-" * 40)
        
        if OPENAI_API_KEY:
            # Full RAG response
            response = rag.query(query, include_sources=True)
            print(f"Answer: {response['response']}")
            
            if response.get('sources'):
                print(f"Sources: {len(response['sources'])} documents")
                for i, source in enumerate(response['sources'][:3]):  # Show top 3 sources
                    print(f"  {i+1}. {source['source']} (similarity: {source['similarity']:.3f})")
        else:
            # Just retrieval
            docs = rag.search_documents(query, top_k=3)
            print(f"Found {len(docs)} relevant documents:")
            for i, doc in enumerate(docs):
                print(f"  {i+1}. {doc['metadata'].get('file_name', 'Unknown')} (similarity: {doc['similarity']:.3f})")
                print(f"     {doc['text'][:100]}...")
    
    # Test summarization
    print("\n6. Testing document summarization...")
    if OPENAI_API_KEY:
        summary = rag.summarize_documents("artificial intelligence and machine learning")
        print(f"Summary: {summary}")
    
    # Export documents
    print("\n7. Exporting documents...")
    rag.export_documents("exported_documents.json")
    
    print("\nExample completed!")


def create_sample_documents():
    """Create sample documents for testing"""
    os.makedirs("sample_docs", exist_ok=True)
    
    # Sample document 1
    with open("sample_docs/ai_basics.txt", "w", encoding="utf-8") as f:
        f.write("""
Artificial Intelligence (AI) is a branch of computer science that aims to create intelligent machines that can perform tasks that typically require human intelligence. These tasks include learning, reasoning, problem-solving, perception, and language understanding.

AI can be categorized into two main types:
1. Narrow AI (Weak AI): Designed for specific tasks like facial recognition or voice assistants
2. General AI (Strong AI): Hypothetical AI that can perform any intellectual task a human can do

The field of AI has been around since the 1950s, but recent advances in computing power, data availability, and algorithms have led to significant breakthroughs in areas like machine learning, deep learning, and natural language processing.
        """)
    
    # Sample document 2
    with open("sample_docs/machine_learning.txt", "w", encoding="utf-8") as f:
        f.write("""
Machine Learning (ML) is a subset of artificial intelligence that focuses on the development of algorithms and statistical models that enable computer systems to improve their performance on a specific task through experience, without being explicitly programmed.

There are three main types of machine learning:
1. Supervised Learning: Learning with labeled training data
2. Unsupervised Learning: Finding patterns in data without labels
3. Reinforcement Learning: Learning through interaction with an environment

Machine learning algorithms build mathematical models based on training data to make predictions or decisions. Common applications include recommendation systems, image recognition, speech recognition, and medical diagnosis.

The process typically involves data collection, data preprocessing, model training, model evaluation, and deployment. Popular machine learning frameworks include TensorFlow, PyTorch, and scikit-learn.
        """)
    
    # Sample document 3
    with open("sample_docs/deep_learning.txt", "w", encoding="utf-8") as f:
        f.write("""
Deep Learning is a subset of machine learning that uses artificial neural networks with multiple layers (hence "deep") to model and understand complex patterns in data. It is inspired by the structure and function of the human brain.

Key characteristics of deep learning:
- Uses neural networks with many hidden layers
- Can automatically learn features from raw data
- Excels at pattern recognition in unstructured data
- Requires large amounts of data and computational power

Common deep learning architectures include:
1. Convolutional Neural Networks (CNNs) for image processing
2. Recurrent Neural Networks (RNNs) for sequential data
3. Transformers for natural language processing

Deep learning has revolutionized fields like computer vision, natural language processing, and speech recognition. It powers many modern AI applications including autonomous vehicles, medical imaging, and language translation systems.
        """)
    
    # Sample document 4
    with open("sample_docs/ai_applications.txt", "w", encoding="utf-8") as f:
        f.write("""
Artificial Intelligence has numerous practical applications across various industries:

Healthcare:
- Medical diagnosis and imaging analysis
- Drug discovery and development
- Personalized treatment recommendations
- Robotic surgery assistance

Transportation:
- Autonomous vehicles
- Traffic optimization
- Route planning and navigation
- Predictive maintenance

Finance:
- Algorithmic trading
- Fraud detection
- Credit scoring
- Risk assessment

Technology:
- Virtual assistants (Siri, Alexa, Google Assistant)
- Recommendation systems (Netflix, Amazon)
- Search engines
- Social media content moderation

Business:
- Customer service chatbots
- Supply chain optimization
- Predictive analytics
- Process automation

These applications demonstrate AI's potential to transform industries and improve efficiency, accuracy, and decision-making across various domains.
        """)
    
    print("Created sample documents in 'sample_docs' directory")


if __name__ == "__main__":
    main()


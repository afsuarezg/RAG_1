"""
Retrieval module for the RAG system
Handles document retrieval and ranking
"""
from typing import List, Dict, Any, Optional, Tuple
import re
from vector_store import VectorStore
from config import TOP_K_RESULTS, SIMILARITY_THRESHOLD


class DocumentRetriever:
    """Handles document retrieval and ranking for the RAG system"""
    
    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store
    
    def retrieve(self, 
                 query: str, 
                 top_k: int = TOP_K_RESULTS,
                 similarity_threshold: float = SIMILARITY_THRESHOLD,
                 filter_metadata: Optional[Dict[str, Any]] = None,
                 rerank: bool = True) -> List[Dict[str, Any]]:
        """
        Retrieve relevant documents for a query
        
        Args:
            query: Search query
            top_k: Number of documents to retrieve
            similarity_threshold: Minimum similarity score
            filter_metadata: Optional metadata filters
            rerank: Whether to rerank results using keyword matching
            
        Returns:
            List of retrieved documents with relevance scores
        """
        # Get initial results from vector store
        results = self.vector_store.search(
            query=query,
            top_k=top_k * 2,  # Get more results for reranking
            similarity_threshold=similarity_threshold,
            filter_metadata=filter_metadata
        )
        
        if not results:
            return []
        
        # Rerank results if requested
        if rerank:
            results = self._rerank_results(query, results)
        
        # Return top_k results
        return results[:top_k]
    
    def _rerank_results(self, query: str, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Rerank results using keyword matching and other heuristics
        
        Args:
            query: Original query
            results: Initial results from vector search
            
        Returns:
            Reranked results
        """
        query_terms = self._extract_keywords(query.lower())
        
        for result in results:
            # Calculate keyword match score
            text = result['text'].lower()
            keyword_score = self._calculate_keyword_score(query_terms, text)
            
            # Calculate position score (earlier mentions are better)
            position_score = self._calculate_position_score(query_terms, text)
            
            # Combine scores
            combined_score = (
                result['similarity'] * 0.6 +  # Vector similarity
                keyword_score * 0.3 +         # Keyword matching
                position_score * 0.1          # Position bonus
            )
            
            result['rerank_score'] = combined_score
            result['keyword_score'] = keyword_score
            result['position_score'] = position_score
        
        # Sort by combined score
        results.sort(key=lambda x: x['rerank_score'], reverse=True)
        
        return results
    
    def _extract_keywords(self, text: str) -> List[str]:
        """Extract keywords from text"""
        # Remove common stop words
        stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
            'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
            'should', 'may', 'might', 'must', 'can', 'this', 'that', 'these',
            'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him',
            'her', 'us', 'them', 'my', 'your', 'his', 'her', 'its', 'our', 'their'
        }
        
        # Extract words
        words = re.findall(r'\b\w+\b', text)
        
        # Filter out stop words and short words
        keywords = [word for word in words if len(word) > 2 and word not in stop_words]
        
        return keywords
    
    def _calculate_keyword_score(self, query_terms: List[str], text: str) -> float:
        """Calculate keyword matching score"""
        if not query_terms:
            return 0.0
        
        text_words = set(re.findall(r'\b\w+\b', text.lower()))
        query_words = set(query_terms)
        
        # Calculate Jaccard similarity
        intersection = len(query_words.intersection(text_words))
        union = len(query_words.union(text_words))
        
        if union == 0:
            return 0.0
        
        return intersection / union
    
    def _calculate_position_score(self, query_terms: List[str], text: str) -> float:
        """Calculate position-based score (earlier mentions are better)"""
        if not query_terms:
            return 0.0
        
        words = text.split()
        total_words = len(words)
        
        if total_words == 0:
            return 0.0
        
        position_scores = []
        for term in query_terms:
            # Find all positions of the term
            positions = [i for i, word in enumerate(words) if term in word.lower()]
            
            if positions:
                # Use the earliest position
                earliest_position = min(positions)
                # Normalize by document length (earlier is better)
                position_score = 1.0 - (earliest_position / total_words)
                position_scores.append(position_score)
        
        return sum(position_scores) / len(position_scores) if position_scores else 0.0
    
    def get_context(self, 
                   query: str, 
                   max_context_length: int = 4000,
                   top_k: int = TOP_K_RESULTS) -> str:
        """
        Get formatted context for generation
        
        Args:
            query: Search query
            max_context_length: Maximum context length in characters
            top_k: Number of documents to retrieve
            
        Returns:
            Formatted context string
        """
        results = self.retrieve(query, top_k=top_k)
        
        if not results:
            return "No relevant documents found."
        
        context_parts = []
        current_length = 0
        
        for i, result in enumerate(results):
            text = result['text']
            metadata = result.get('metadata', {})
            similarity = result.get('similarity', 0.0)
            
            # Add source information
            source = metadata.get('file_name', f'Document {i+1}')
            
            # Format the context part
            context_part = f"[Source: {source}]\n{text}\n"
            
            # Check if adding this part would exceed the limit
            if current_length + len(context_part) > max_context_length:
                break
            
            context_parts.append(context_part)
            current_length += len(context_part)
        
        return "\n".join(context_parts)
    
    def get_detailed_results(self, 
                           query: str, 
                           top_k: int = TOP_K_RESULTS) -> Dict[str, Any]:
        """
        Get detailed retrieval results with metadata
        
        Args:
            query: Search query
            top_k: Number of documents to retrieve
            
        Returns:
            Detailed results with statistics
        """
        results = self.retrieve(query, top_k=top_k)
        
        if not results:
            return {
                'query': query,
                'results': [],
                'total_found': 0,
                'average_similarity': 0.0,
                'sources': []
            }
        
        # Calculate statistics
        similarities = [r.get('similarity', 0.0) for r in results]
        average_similarity = sum(similarities) / len(similarities)
        
        # Get unique sources
        sources = list(set(r.get('metadata', {}).get('file_name', 'Unknown') for r in results))
        
        return {
            'query': query,
            'results': results,
            'total_found': len(results),
            'average_similarity': average_similarity,
            'sources': sources,
            'top_similarity': max(similarities) if similarities else 0.0,
            'min_similarity': min(similarities) if similarities else 0.0
        }


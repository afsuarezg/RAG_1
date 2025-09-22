"""
Generation module for the RAG system
Handles LLM integration and response generation
"""
import os
from typing import List, Dict, Any, Optional
import openai
from openai import OpenAI
from config import (
    OPENAI_API_KEY, OPENAI_MODEL, MAX_TOKENS, TEMPERATURE, DEFAULT_SYSTEM_PROMPT
)


class ResponseGenerator:
    """Handles response generation using OpenAI's GPT models"""
    
    def __init__(self, 
                 api_key: str = OPENAI_API_KEY,
                 model: str = OPENAI_MODEL,
                 max_tokens: int = MAX_TOKENS,
                 temperature: float = TEMPERATURE):
        """
        Initialize the response generator
        
        Args:
            api_key: OpenAI API key
            model: Model name to use
            max_tokens: Maximum tokens in response
            temperature: Temperature for generation
        """
        if not api_key:
            raise ValueError("OpenAI API key is required")
        
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
    
    def generate_response(self, 
                         query: str, 
                         context: str,
                         system_prompt: Optional[str] = None,
                         conversation_history: Optional[List[Dict[str, str]]] = None) -> Dict[str, Any]:
        """
        Generate a response based on query and context
        
        Args:
            query: User query
            context: Retrieved context
            system_prompt: Custom system prompt
            conversation_history: Previous conversation turns
            
        Returns:
            Generated response with metadata
        """
        try:
            # Prepare messages
            messages = self._prepare_messages(query, context, system_prompt, conversation_history)
            
            # Generate response
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=self.max_tokens,
                temperature=self.temperature
            )
            
            # Extract response
            generated_text = response.choices[0].message.content
            usage = response.usage
            
            return {
                'response': generated_text,
                'model': self.model,
                'usage': {
                    'prompt_tokens': usage.prompt_tokens,
                    'completion_tokens': usage.completion_tokens,
                    'total_tokens': usage.total_tokens
                },
                'finish_reason': response.choices[0].finish_reason
            }
            
        except Exception as e:
            return {
                'response': f"Error generating response: {str(e)}",
                'error': str(e),
                'model': self.model,
                'usage': {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}
            }
    
    def _prepare_messages(self, 
                         query: str, 
                         context: str,
                         system_prompt: Optional[str] = None,
                         conversation_history: Optional[List[Dict[str, str]]] = None) -> List[Dict[str, str]]:
        """Prepare messages for the API call"""
        messages = []
        
        # Add system prompt
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        else:
            # Use default system prompt with context
            system_content = DEFAULT_SYSTEM_PROMPT.format(context=context, question=query)
            messages.append({"role": "system", "content": system_content})
        
        # Add conversation history
        if conversation_history:
            for turn in conversation_history:
                if 'role' in turn and 'content' in turn:
                    messages.append({
                        "role": turn['role'],
                        "content": turn['content']
                    })
        
        # Add current query
        messages.append({"role": "user", "content": query})
        
        return messages
    
    def generate_with_sources(self, 
                             query: str, 
                             retrieved_docs: List[Dict[str, Any]],
                             system_prompt: Optional[str] = None) -> Dict[str, Any]:
        """
        Generate response with source citations
        
        Args:
            query: User query
            retrieved_docs: Retrieved documents with metadata
            system_prompt: Custom system prompt
            
        Returns:
            Response with source citations
        """
        if not retrieved_docs:
            return {
                'response': "I couldn't find any relevant information to answer your question.",
                'sources': [],
                'model': self.model
            }
        
        # Format context with source information
        context_parts = []
        sources = []
        
        for i, doc in enumerate(retrieved_docs):
            text = doc['text']
            metadata = doc.get('metadata', {})
            similarity = doc.get('similarity', 0.0)
            
            source_name = metadata.get('file_name', f'Source {i+1}')
            sources.append({
                'source': source_name,
                'similarity': similarity,
                'metadata': metadata
            })
            
            context_parts.append(f"[{i+1}] {text}")
        
        context = "\n\n".join(context_parts)
        
        # Create system prompt with source citation instructions
        if not system_prompt:
            system_prompt = f"""You are a helpful assistant that answers questions based on the provided context. 
Use the following pieces of context to answer the user's question. When referencing information from the context, 
cite the source using [1], [2], etc. format.

Context:
{context}

Question: {{question}}

Answer:"""
        
        # Generate response
        response_data = self.generate_response(
            query=query,
            context=context,
            system_prompt=system_prompt
        )
        
        # Add sources to response
        response_data['sources'] = sources
        response_data['num_sources'] = len(sources)
        
        return response_data
    
    def generate_streaming(self, 
                          query: str, 
                          context: str,
                          system_prompt: Optional[str] = None):
        """
        Generate streaming response (generator function)
        
        Args:
            query: User query
            context: Retrieved context
            system_prompt: Custom system prompt
            
        Yields:
            Response chunks
        """
        try:
            messages = self._prepare_messages(query, context, system_prompt)
            
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                stream=True
            )
            
            for chunk in stream:
                if chunk.choices[0].delta.content is not None:
                    yield chunk.choices[0].delta.content
                    
        except Exception as e:
            yield f"Error generating streaming response: {str(e)}"
    
    def summarize_documents(self, 
                           documents: List[Dict[str, Any]], 
                           max_length: int = 500) -> str:
        """
        Summarize a list of documents
        
        Args:
            documents: List of documents to summarize
            max_length: Maximum length of summary
            
        Returns:
            Document summary
        """
        if not documents:
            return "No documents to summarize."
        
        # Combine document texts
        combined_text = "\n\n".join([doc['text'] for doc in documents])
        
        # Create summarization prompt
        prompt = f"""Please provide a concise summary of the following documents in no more than {max_length} words:

{combined_text}

Summary:"""
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_length,
                temperature=0.3  # Lower temperature for more focused summaries
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            return f"Error generating summary: {str(e)}"
    
    def extract_key_points(self, 
                          documents: List[Dict[str, Any]], 
                          max_points: int = 5) -> List[str]:
        """
        Extract key points from documents
        
        Args:
            documents: List of documents
            max_points: Maximum number of key points
            
        Returns:
            List of key points
        """
        if not documents:
            return []
        
        # Combine document texts
        combined_text = "\n\n".join([doc['text'] for doc in documents])
        
        # Create extraction prompt
        prompt = f"""Extract the {max_points} most important key points from the following text. 
Present each point as a clear, concise bullet point:

{combined_text}

Key Points:"""
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=500,
                temperature=0.3
            )
            
            # Parse bullet points
            content = response.choices[0].message.content
            points = [point.strip() for point in content.split('\n') if point.strip()]
            
            return points[:max_points]
            
        except Exception as e:
            return [f"Error extracting key points: {str(e)}"]


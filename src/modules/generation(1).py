"""Answer generation module using LLMs"""

from typing import List, Dict, Optional
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch


class AnswerGenerator:
    """Generate answers using LLMs based on retrieved context"""
    
    def __init__(
        self,
        model_name: str = "google/flan-t5-base",
        max_length: int = 512,
        temperature: float = 0.7,
        use_openai: bool = False,
        openai_api_key: Optional[str] = None
    ):
        """
        Initialize answer generator
        
        Args:
            model_name: Name of the LLM model
            max_length: Maximum length of generated answer
            temperature: Temperature for generation
            use_openai: Whether to use OpenAI API
            openai_api_key: OpenAI API key
        """
        self.model_name = model_name
        self.max_length = max_length
        self.temperature = temperature
        self.use_openai = use_openai
        
        if use_openai:
            if not openai_api_key:
                raise ValueError("OpenAI API key required when use_openai=True")
            
            try:
                import openai
                self.openai = openai
                self.openai.api_key = openai_api_key
                print("Using OpenAI API for generation")
            except ImportError:
                raise ImportError(
                    "openai package required for OpenAI support. "
                    "Install it with: pip install openai"
                )
        else:
            # Load local model
            print(f"Loading generation model: {model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
            
            # Move to GPU if available
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model = self.model.to(self.device)
            print(f"Model loaded on {self.device}")
    
    def generate(
        self,
        query: str,
        context_chunks: List[Dict],
        max_context_length: int = 2000
    ) -> Dict:
        """
        Generate answer based on query and retrieved context
        
        Args:
            query: User query
            context_chunks: List of retrieved chunks with metadata
            max_context_length: Maximum length of context to use
            
        Returns:
            Dict with answer and metadata
        """
        # Format context
        context = self._format_context(context_chunks, max_context_length)
        
        # Create prompt
        prompt = self._create_prompt(query, context)
        
        # Generate answer
        if self.use_openai:
            answer = self._generate_openai(prompt)
        else:
            answer = self._generate_local(prompt)
        
        # Prepare response
        response = {
            'answer': answer,
            'query': query,
            'num_sources': len(context_chunks),
            'sources': [
                {
                    'chunk_id': chunk['chunk_id'],
                    'text': chunk['chunk'][:200] + '...' if len(chunk['chunk']) > 200 else chunk['chunk'],
                    'score': chunk['score'],
                    'metadata': chunk['metadata']
                }
                for chunk in context_chunks
            ]
        }
        
        return response
    
    def _format_context(
        self,
        chunks: List[Dict],
        max_length: int
    ) -> str:
        """
        Format retrieved chunks into context string
        
        Args:
            chunks: List of chunk dicts
            max_length: Maximum context length
            
        Returns:
            Formatted context string
        """
        context_parts = []
        current_length = 0
        
        for i, chunk in enumerate(chunks):
            chunk_text = chunk['chunk']
            chunk_length = len(chunk_text)
            
            if current_length + chunk_length > max_length:
                break
            
            context_parts.append(f"[Source {i+1}] {chunk_text}")
            current_length += chunk_length
        
        return "\n\n".join(context_parts)
    
    def _create_prompt(self, query: str, context: str) -> str:
        """
        Create prompt for the LLM
        
        Args:
            query: User query
            context: Formatted context
            
        Returns:
            Prompt string
        """
        if not context:
            return f"Question: {query}\n\nAnswer based on general knowledge:"
        
        prompt = f"""Answer the following question based on the provided context. If the answer cannot be found in the context, say so.

Context:
{context}

Question: {query}

Answer:"""
        
        return prompt
    
    def _generate_local(self, prompt: str) -> str:
        """
        Generate answer using local model
        
        Args:
            prompt: Input prompt
            
        Returns:
            Generated answer
        """
        # Tokenize
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            max_length=1024,
            truncation=True
        ).to(self.device)
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=self.max_length,
                temperature=self.temperature,
                do_sample=True,
                top_p=0.9,
                num_return_sequences=1
            )
        
        # Decode
        answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        return answer.strip()
    
    def _generate_openai(self, prompt: str) -> str:
        """
        Generate answer using OpenAI API
        
        Args:
            prompt: Input prompt
            
        Returns:
            Generated answer
        """
        try:
            response = self.openai.ChatCompletion.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that answers questions based on provided context."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=self.max_length,
                temperature=self.temperature
            )
            
            answer = response.choices[0].message.content
            return answer.strip()
        
        except Exception as e:
            return f"Error generating answer with OpenAI: {str(e)}"
    
    def generate_simple(self, query: str) -> str:
        """
        Generate answer without context (for testing)
        
        Args:
            query: User query
            
        Returns:
            Generated answer
        """
        prompt = f"Question: {query}\n\nAnswer:"
        
        if self.use_openai:
            return self._generate_openai(prompt)
        else:
            return self._generate_local(prompt)
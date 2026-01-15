"""Embedding generation module using sentence transformers"""

import numpy as np
from typing import List, Union, Optional
from sentence_transformers import SentenceTransformer
import torch


class EmbeddingModel:
    """Generate embeddings using sentence transformers"""
    
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
        batch_size: int = 32
    ):
        """
        Initialize embedding model
        
        Args:
            model_name: Name of the sentence transformer model
            device: Device to run on (cpu/cuda)
            batch_size: Batch size for encoding
        """
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        
        # Load model
        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        
        # Move to device if CUDA is available
        if device == "cuda" and torch.cuda.is_available():
            self.model = self.model.to(device)
        elif device == "cuda":
            print("CUDA not available, using CPU")
            self.device = "cpu"
        
        # Cache for embeddings
        self._embedding_cache = {}
    
    def embed(
        self,
        texts: Union[str, List[str]],
        use_cache: bool = True
    ) -> np.ndarray:
        """
        Generate embeddings for text(s)
        
        Args:
            texts: Single text or list of texts
            use_cache: Whether to use cached embeddings
            
        Returns:
            Numpy array of embeddings
        """
        # Convert single text to list
        if isinstance(texts, str):
            texts = [texts]
            single_input = True
        else:
            single_input = False
        
        # Check cache
        if use_cache:
            uncached_texts = []
            cached_embeddings = []
            cached_indices = []
            
            for i, text in enumerate(texts):
                if text in self._embedding_cache:
                    cached_embeddings.append(self._embedding_cache[text])
                    cached_indices.append(i)
                else:
                    uncached_texts.append(text)
            
            # If all texts are cached, return cached embeddings
            if not uncached_texts:
                embeddings = np.array(cached_embeddings)
                return embeddings[0] if single_input else embeddings
        else:
            uncached_texts = texts
            cached_embeddings = []
            cached_indices = []
        
        # Generate embeddings for uncached texts
        if uncached_texts:
            new_embeddings = self.model.encode(
                uncached_texts,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True
            )
            
            # Cache new embeddings
            if use_cache:
                for text, embedding in zip(uncached_texts, new_embeddings):
                    self._embedding_cache[text] = embedding
        else:
            new_embeddings = np.array([])
        
        # Combine cached and new embeddings in correct order
        if cached_embeddings:
            all_embeddings = np.zeros((len(texts), new_embeddings.shape[1]))
            
            # Place cached embeddings
            for i, embedding in zip(cached_indices, cached_embeddings):
                all_embeddings[i] = embedding
            
            # Place new embeddings
            uncached_idx = 0
            for i in range(len(texts)):
                if i not in cached_indices:
                    all_embeddings[i] = new_embeddings[uncached_idx]
                    uncached_idx += 1
            
            embeddings = all_embeddings
        else:
            embeddings = new_embeddings
        
        # Return single embedding if single input
        return embeddings[0] if single_input else embeddings
    
    def embed_batch(
        self,
        texts: List[str],
        batch_size: Optional[int] = None
    ) -> np.ndarray:
        """
        Generate embeddings in batches
        
        Args:
            texts: List of texts
            batch_size: Override default batch size
            
        Returns:
            Numpy array of embeddings
        """
        batch_size = batch_size or self.batch_size
        
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=len(texts) > 100,
            convert_to_numpy=True
        )
        
        return embeddings
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings"""
        return self.model.get_sentence_embedding_dimension()
    
    def clear_cache(self):
        """Clear the embedding cache"""
        self._embedding_cache.clear()
    
    def cache_size(self) -> int:
        """Get the number of cached embeddings"""
        return len(self._embedding_cache)
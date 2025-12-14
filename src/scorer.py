"""
Perplexity Scorer Module

Uses local Qwen2.5-1.5B-Instruct model to score sentence fluency.
Lower perplexity = more natural sentence.
"""

import torch
from typing import Optional, List
from transformers import AutoModelForCausalLM, AutoTokenizer


class PerplexityScorer:
    """
    Scores sentences using a local language model.
    Uses cross-entropy loss as a proxy for perplexity.
    """
    
    def __init__(self, model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"):
        """
        Initialize the scorer with a language model.
        
        Args:
            model_name: HuggingFace model name or local path
        """
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = None
        self.model = None
        self._loaded = False
    
    def load(self) -> None:
        """Load the model and tokenizer."""
        if self._loaded:
            return
        
        print(f"Loading model {self.model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else None,
            trust_remote_code=True
        )
        
        if self.device == "cpu":
            self.model = self.model.to(self.device)
        
        self.model.eval()
        self._loaded = True
        print(f"Model loaded on {self.device}")
    
    def score(self, sentence: str) -> float:
        """
        Calculate perplexity score for a sentence.
        
        Args:
            sentence: Chinese sentence to score
            
        Returns:
            Perplexity score (lower = more natural)
        """
        if not self._loaded:
            self.load()
        
        if not sentence:
            return float('inf')
        
        # Tokenize
        inputs = self.tokenizer(
            sentence, 
            return_tensors="pt",
            add_special_tokens=True
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Calculate loss (negative log likelihood)
        with torch.no_grad():
            outputs = self.model(**inputs, labels=inputs["input_ids"])
            loss = outputs.loss.item()
        
        # Loss is cross-entropy, which approximates log perplexity
        # Perplexity = exp(loss)
        return loss
    
    def score_batch(self, sentences: List[str]) -> List[float]:
        """
        Score multiple sentences efficiently.
        
        Args:
            sentences: List of sentences to score
            
        Returns:
            List of perplexity scores
        """
        if not self._loaded:
            self.load()
        
        scores = []
        for sentence in sentences:
            scores.append(self.score(sentence))
        
        return scores
    
    def rank_sentences(self, sentences: List[str]) -> List[tuple]:
        """
        Rank sentences by perplexity (best first).
        
        Args:
            sentences: List of sentences to rank
            
        Returns:
            List of (sentence, score) tuples, sorted by score ascending
        """
        scores = self.score_batch(sentences)
        ranked = sorted(zip(sentences, scores), key=lambda x: x[1])
        return ranked


class CachedScorer:
    """
    Wrapper that caches scores to avoid redundant model calls.
    """
    
    def __init__(self, scorer: PerplexityScorer):
        self.scorer = scorer
        self.cache = {}
    
    def score(self, sentence: str) -> float:
        if sentence not in self.cache:
            self.cache[sentence] = self.scorer.score(sentence)
        return self.cache[sentence]
    
    def clear_cache(self) -> None:
        self.cache.clear()
    
    def cache_stats(self) -> dict:
        return {
            'cache_size': len(self.cache),
            'cache_hit_rate': 'N/A'  # Would need to track hits/misses
        }

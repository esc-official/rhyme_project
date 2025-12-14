"""
Pinyin Sentence Generator

Main pipeline combining all components:
1. Load pinyin database and word bank
2. Build word lattice from regex patterns
3. Search for optimal sentence using beam search + GPT scoring
"""

from typing import List, Dict, Optional
from pathlib import Path

from .pinyin_db import PinyinDatabase
from .lattice import WordLattice
from .search import BeamSearch, GreedySearch
from .scorer import PerplexityScorer, CachedScorer


class PinyinSentenceGenerator:
    """
    Generate meaningful Chinese sentences from pinyin regex patterns.
    """
    
    def __init__(self,
                 word_bank_path: Optional[str] = None,
                 model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
                 lazy_load: bool = True):
        """
        Initialize the generator.
        
        Args:
            word_bank_path: Path to word bank file
            model_name: HuggingFace model for scoring
            lazy_load: If True, delay model loading until first use
        """
        self.word_bank_path = word_bank_path
        self.model_name = model_name
        
        # Initialize components
        self.pinyin_db = PinyinDatabase()
        self.scorer = PerplexityScorer(model_name)
        self.cached_scorer = CachedScorer(self.scorer)
        
        self._initialized = False
        
        if not lazy_load:
            self._initialize()
    
    def _initialize(self) -> None:
        """Load word bank and model."""
        if self._initialized:
            return
        
        # Load word bank if provided
        if self.word_bank_path and Path(self.word_bank_path).exists():
            print(f"Loading word bank from {self.word_bank_path}...")
            self.pinyin_db.load_word_bank(self.word_bank_path)
            print(f"Loaded {len(self.pinyin_db.words)} words, "
                  f"{len(self.pinyin_db.char_to_pinyin)} unique characters")
        
        # Load scoring model
        self.scorer.load()
        
        self._initialized = True
    
    def generate(self,
                 regex_patterns: List[str],
                 beam_width: int = 10,
                 length_bonus: float = 0.1,
                 top_k: int = 5) -> Dict:
        """
        Generate sentence(s) matching the regex patterns.
        
        Args:
            regex_patterns: List of TONE3 pinyin regex patterns
            beam_width: Number of candidates to keep in beam search
            length_bonus: Bonus for using longer words
            top_k: Number of top results to return
            
        Returns:
            Dict with best sentence, alternatives, and metadata
        """
        self._initialize()
        
        # Clear scorer cache for new generation
        self.cached_scorer.clear_cache()
        
        # Build word lattice
        print(f"Building lattice for {len(regex_patterns)} positions...")
        lattice = WordLattice(self.pinyin_db)
        lattice.build(regex_patterns)
        
        stats = lattice.stats()
        print(f"Lattice stats: {stats}")
        
        if not lattice.is_valid():
            return {
                'success': False,
                'error': 'No valid path through lattice',
                'stats': stats
            }
        
        # Run beam search
        print(f"Running beam search (width={beam_width})...")
        search = BeamSearch(
            lattice=lattice,
            score_fn=self.cached_scorer.score,
            beam_width=beam_width,
            length_bonus=length_bonus
        )
        
        results = search.search_top_k(top_k)
        
        if not results:
            return {
                'success': False,
                'error': 'Beam search found no complete paths',
                'stats': stats
            }
        
        best = results[0]
        
        return {
            'success': True,
            'sentence': best['sentence'],
            'score': best['score'],
            'words': best['words'],
            'pinyin': best['pinyin'],
            'alternatives': results[1:] if len(results) > 1 else [],
            'stats': stats,
            'cache_stats': self.cached_scorer.cache_stats()
        }
    
    def generate_greedy(self, regex_patterns: List[str]) -> Dict:
        """
        Generate sentence using greedy search (faster, less optimal).
        """
        self._initialize()
        
        # Build lattice
        lattice = WordLattice(self.pinyin_db)
        lattice.build(regex_patterns)
        
        if not lattice.is_valid():
            return {
                'success': False,
                'error': 'No valid path through lattice'
            }
        
        # Greedy search
        search = GreedySearch(
            lattice=lattice,
            score_fn=self.cached_scorer.score
        )
        
        result = search.search()
        
        if not result:
            return {
                'success': False,
                'error': 'Greedy search found no path'
            }
        
        return {
            'success': True,
            'sentence': result.get_sentence(),
            'score': result.score,
            'words': result.words,
            'pinyin': result.pinyin_seq
        }
    
    def validate_patterns(self, regex_patterns: List[str]) -> Dict:
        """
        Validate regex patterns without generating a sentence.
        Returns information about each position's coverage.
        """
        self._initialize()
        
        lattice = WordLattice(self.pinyin_db)
        lattice.build(regex_patterns)
        
        position_info = []
        for i in range(len(regex_patterns)):
            nodes = lattice.get_nodes_at(i)
            position_info.append({
                'position': i,
                'pattern': regex_patterns[i],
                'num_options': len(nodes),
                'sample_words': [n.word for n in nodes[:5]]
            })
        
        return {
            'valid': lattice.is_valid(),
            'positions': position_info,
            'stats': lattice.stats()
        }

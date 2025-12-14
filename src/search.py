"""
Beam Search Module

Implements beam search over the word lattice to find optimal sentences.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Callable, Optional
from heapq import heappush, heappop, nsmallest

from .lattice import WordLattice, LatticeNode


@dataclass(order=True)
class BeamState:
    """
    A state in the beam search representing a partial sentence.
    """
    score: float                                    # Total score (lower = better)
    position: int = field(compare=False)            # Current position in sequence
    words: List[str] = field(compare=False)         # Words selected so far
    pinyin_seq: List[str] = field(compare=False)    # Pinyin for each character
    
    def get_sentence(self) -> str:
        """Get the sentence formed by the words."""
        return ''.join(self.words)
    
    def copy_with_node(self, node: LatticeNode, new_score: float) -> 'BeamState':
        """Create a new state by extending with a lattice node."""
        return BeamState(
            score=new_score,
            position=node.end_pos,
            words=self.words + [node.word],
            pinyin_seq=self.pinyin_seq + node.pinyin_seq
        )


class BeamSearch:
    """
    Beam search algorithm for finding optimal paths through the lattice.
    """
    
    def __init__(self, 
                 lattice: WordLattice,
                 score_fn: Callable[[str], float],
                 beam_width: int = 10,
                 length_bonus: float = 0.1):
        """
        Initialize beam search.
        
        Args:
            lattice: Word lattice to search
            score_fn: Function to score partial sentences (lower = better)
            beam_width: Number of candidates to keep at each step
            length_bonus: Bonus for using longer words (encourages word coherence)
        """
        self.lattice = lattice
        self.score_fn = score_fn
        self.beam_width = beam_width
        self.length_bonus = length_bonus
    
    def search(self) -> List[BeamState]:
        """
        Perform beam search to find the best sentences.
        
        Returns:
            List of BeamState objects representing complete sentences,
            sorted by score (best first)
        """
        n_positions = self.lattice.n_positions
        
        # Initialize beam with empty state
        initial_state = BeamState(
            score=0.0,
            position=0,
            words=[],
            pinyin_seq=[]
        )
        
        beam = [initial_state]
        complete = []
        
        iteration = 0
        max_iterations = n_positions * 2  # Safety limit
        
        while beam and iteration < max_iterations:
            iteration += 1
            candidates = []
            
            for state in beam:
                if state.position >= n_positions:
                    # This is a complete sentence
                    complete.append(state)
                    continue
                
                # Expand state with all possible next nodes
                nodes = self.lattice.get_nodes_at(state.position)
                
                for node in nodes:
                    # Create new sentence
                    new_sentence = state.get_sentence() + node.word
                    
                    # Score the partial sentence
                    base_score = self.score_fn(new_sentence)
                    
                    # Apply length bonus (favor longer words)
                    word_len = len(node.word)
                    length_adjustment = -self.length_bonus * (word_len - 1)
                    
                    new_score = base_score + length_adjustment
                    
                    new_state = state.copy_with_node(node, new_score)
                    candidates.append(new_state)
            
            # Keep top beam_width candidates
            if candidates:
                candidates.sort(key=lambda s: s.score)
                beam = candidates[:self.beam_width]
            else:
                beam = []
        
        # Sort complete sentences by score
        complete.sort(key=lambda s: s.score)
        return complete[:self.beam_width]
    
    def search_top_k(self, k: int = 5) -> List[Dict]:
        """
        Search and return top k results with details.
        
        Returns:
            List of dicts with sentence, score, words, and pinyin
        """
        results = self.search()
        
        return [
            {
                'sentence': state.get_sentence(),
                'score': state.score,
                'words': state.words,
                'pinyin': state.pinyin_seq
            }
            for state in results[:k]
        ]


class GreedySearch:
    """
    Simple greedy search for faster (but less optimal) results.
    """
    
    def __init__(self, 
                 lattice: WordLattice,
                 score_fn: Callable[[str], float]):
        self.lattice = lattice
        self.score_fn = score_fn
    
    def search(self) -> Optional[BeamState]:
        """
        Perform greedy search, always picking the best next node.
        """
        n_positions = self.lattice.n_positions
        
        state = BeamState(
            score=0.0,
            position=0,
            words=[],
            pinyin_seq=[]
        )
        
        while state.position < n_positions:
            nodes = self.lattice.get_nodes_at(state.position)
            
            if not nodes:
                return None  # No path found
            
            # Score each option and pick the best
            best_node = None
            best_score = float('inf')
            
            for node in nodes:
                new_sentence = state.get_sentence() + node.word
                score = self.score_fn(new_sentence)
                
                if score < best_score:
                    best_score = score
                    best_node = node
            
            state = state.copy_with_node(best_node, best_score)
        
        return state

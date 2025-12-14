"""
Word Lattice Module

Builds a lattice graph from pinyin regex patterns and word bank.
Each node represents a word/character that can fill positions in the pattern.
"""

import re
from dataclasses import dataclass
from typing import Dict, List, Tuple, Set, Optional
from collections import defaultdict

from .pinyin_db import PinyinDatabase, get_char_pinyin_tone3


@dataclass
class LatticeNode:
    """
    A node in the word lattice representing a word spanning positions.
    """
    start_pos: int          # Starting position in regex sequence (inclusive)
    end_pos: int            # Ending position (exclusive)
    word: str               # Chinese word/character
    pinyin_seq: List[str]   # TONE3 pinyin for each character
    
    def __hash__(self):
        return hash((self.start_pos, self.end_pos, self.word))
    
    def __eq__(self, other):
        if not isinstance(other, LatticeNode):
            return False
        return (self.start_pos == other.start_pos and 
                self.end_pos == other.end_pos and 
                self.word == other.word)


class WordLattice:
    """
    A word lattice for finding valid word sequences matching regex patterns.
    """
    
    MAX_WORD_LEN = 8  # Maximum word length to consider
    
    def __init__(self, pinyin_db: PinyinDatabase):
        self.pinyin_db = pinyin_db
        # lattice[start_pos] = list of LatticeNodes starting at that position
        self.lattice: Dict[int, List[LatticeNode]] = defaultdict(list)
        self.n_positions = 0
    
    def build(self, regex_patterns: List[str]) -> None:
        """
        Build the lattice from a sequence of regex patterns.
        Each pattern corresponds to one character position.
        """
        self.n_positions = len(regex_patterns)
        self.lattice.clear()
        
        # Compile regex patterns for efficiency
        compiled_patterns = []
        for pattern in regex_patterns:
            try:
                compiled_patterns.append(re.compile('^' + pattern + '$'))
            except re.error:
                # If pattern is invalid, make it match nothing
                compiled_patterns.append(re.compile('^$'))
        
        # Try multi-character words from word bank
        self._add_words_from_bank(compiled_patterns)
        
        # Add single characters for positions not covered
        self._add_single_chars(compiled_patterns)
    
    def _add_words_from_bank(self, patterns: List[re.Pattern]) -> None:
        """Add words from word bank that match the patterns."""
        for word in self.pinyin_db.get_all_words():
            word_len = len(word)
            if word_len > self.MAX_WORD_LEN:
                continue
            
            pinyin_seq = self.pinyin_db.get_word_pinyin(word)
            if len(pinyin_seq) != word_len:
                continue
            
            # Try placing this word at each valid starting position
            for start in range(self.n_positions - word_len + 1):
                end = start + word_len
                
                # Check if all characters match their corresponding patterns
                matches = True
                for i, py in enumerate(pinyin_seq):
                    if not patterns[start + i].match(py):
                        matches = False
                        break
                
                if matches:
                    node = LatticeNode(
                        start_pos=start,
                        end_pos=end,
                        word=word,
                        pinyin_seq=pinyin_seq
                    )
                    self.lattice[start].append(node)
    
    def _add_single_chars(self, patterns: List[re.Pattern]) -> None:
        """
        Add single characters for each position.
        Uses pypinyin for comprehensive coverage.
        """
        # Common Chinese characters to try (basic 3500 + common)
        # We'll use characters from the word bank + pypinyin lookup
        all_chars = self.pinyin_db.get_all_chars()
        
        for pos in range(self.n_positions):
            pattern = patterns[pos]
            
            # Try all known characters
            for char in all_chars:
                pinyins = self.pinyin_db.get_char_pinyin(char)
                for py in pinyins:
                    if pattern.match(py):
                        node = LatticeNode(
                            start_pos=pos,
                            end_pos=pos + 1,
                            word=char,
                            pinyin_seq=[py]
                        )
                        # Avoid duplicates
                        if node not in self.lattice[pos]:
                            self.lattice[pos].append(node)
                        break  # Only add each char once per position
    
    def get_nodes_at(self, position: int) -> List[LatticeNode]:
        """Get all nodes starting at a position."""
        return self.lattice.get(position, [])
    
    def get_all_nodes(self) -> List[LatticeNode]:
        """Get all nodes in the lattice."""
        nodes = []
        for pos_nodes in self.lattice.values():
            nodes.extend(pos_nodes)
        return nodes
    
    def has_path_to_end(self, position: int) -> bool:
        """Check if there's a path from position to end."""
        if position >= self.n_positions:
            return True
        
        for node in self.lattice.get(position, []):
            if self.has_path_to_end(node.end_pos):
                return True
        return False
    
    def is_valid(self) -> bool:
        """Check if a complete path exists through the lattice."""
        return self.has_path_to_end(0)
    
    def stats(self) -> Dict:
        """Get statistics about the lattice."""
        total_nodes = sum(len(nodes) for nodes in self.lattice.values())
        max_nodes = max(len(nodes) for nodes in self.lattice.values()) if self.lattice else 0
        coverage = sum(1 for pos in range(self.n_positions) if self.lattice.get(pos))
        
        return {
            'n_positions': self.n_positions,
            'total_nodes': total_nodes,
            'max_nodes_at_position': max_nodes,
            'positions_covered': coverage,
            'is_complete': coverage == self.n_positions
        }

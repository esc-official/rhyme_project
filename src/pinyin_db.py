"""
Pinyin Database Module

Handles loading and converting pinyin between formats:
- Tone marks (e.g., b¨¤o) from word bank
- TONE3 format (e.g., bao4) for regex matching
"""

import re
from typing import Dict, List, Set
from pypinyin import pinyin, Style

# Tone mark to number mapping
TONE_MARKS = {
    '¨¡': ('a', '1'), '¨¢': ('a', '2'), '¨£': ('a', '3'), '¨¤': ('a', '4'),
    '¨¥': ('e', '1'), '¨¦': ('e', '2'), '¨§': ('e', '3'), '¨¨': ('e', '4'),
    '¨©': ('i', '1'), '¨ª': ('i', '2'), '¨«': ('i', '3'), '¨¬': ('i', '4'),
    '¨­': ('o', '1'), '¨®': ('o', '2'), '¨¯': ('o', '3'), '¨°': ('o', '4'),
    '¨±': ('u', '1'), '¨²': ('u', '2'), '¨³': ('u', '3'), '¨´': ('u', '4'),
    '¨µ': ('v', '1'), '¨¶': ('v', '2'), '¨·': ('v', '3'), '¨¸': ('v', '4'),
    '¨¹': ('v', '5'),  # neutral tone
    '¨½': ('n', '2'), '¨¾': ('n', '3'), '¨¿': ('n', '4'),
    '¨¼': ('m', '2'),
}


def tone_mark_to_tone3(pinyin_with_mark: str) -> str:
    """
    Convert pinyin with tone marks to TONE3 format.
    e.g., 'b¨¤o' -> 'bao4', 'zh¨¤' -> 'zha4'
    """
    result = []
    tone = '5'  # Default neutral tone
    
    for char in pinyin_with_mark:
        if char in TONE_MARKS:
            base, t = TONE_MARKS[char]
            result.append(base)
            tone = t
        else:
            result.append(char)
    
    # Handle '¨¹' -> 'v' conversion (common in pypinyin TONE3)
    result_str = ''.join(result)
    result_str = result_str.replace('¨¹', 'v')
    
    return result_str + tone


def get_char_pinyin_tone3(char: str) -> List[str]:
    """
    Get all possible TONE3 pinyin for a single Chinese character.
    Uses pypinyin library.
    """
    try:
        # Get pinyin with heteronym support
        results = pinyin(char, style=Style.TONE3, heteronym=True)
        if results and results[0]:
            return results[0]
    except Exception:
        pass
    return []


class PinyinDatabase:
    """
    Database for character-to-pinyin mappings.
    Combines word bank data with pypinyin for single characters.
    """
    
    def __init__(self):
        # char -> set of TONE3 pinyin
        self.char_to_pinyin: Dict[str, Set[str]] = {}
        # word -> list of TONE3 pinyin (one per character)
        self.word_to_pinyin: Dict[str, List[str]] = {}
        # All known words
        self.words: Set[str] = set()
    
    def load_word_bank(self, filepath: str) -> None:
        """
        Load word bank from file.
        Format: ´ÊÓï: p¨©n y¨©n (one per line)
        """
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or ':' not in line:
                    continue
                
                parts = line.split(':', 1)
                if len(parts) != 2:
                    continue
                
                word = parts[0].strip()
                pinyin_str = parts[1].strip()
                
                if not word:
                    continue
                
                # Split pinyin by spaces
                pinyin_parts = pinyin_str.split()
                
                # Check length matches
                if len(pinyin_parts) != len(word):
                    continue
                
                # Convert each pinyin to TONE3 format
                tone3_list = []
                valid = True
                for py in pinyin_parts:
                    tone3 = tone_mark_to_tone3(py)
                    if not tone3:
                        valid = False
                        break
                    tone3_list.append(tone3)
                
                if not valid:
                    continue
                
                # Store word and pinyin
                self.words.add(word)
                self.word_to_pinyin[word] = tone3_list
                
                # Update character mappings
                for char, py in zip(word, tone3_list):
                    if char not in self.char_to_pinyin:
                        self.char_to_pinyin[char] = set()
                    self.char_to_pinyin[char].add(py)
    
    def get_word_pinyin(self, word: str) -> List[str]:
        """Get TONE3 pinyin list for a word."""
        if word in self.word_to_pinyin:
            return self.word_to_pinyin[word]
        return []
    
    def get_char_pinyin(self, char: str) -> List[str]:
        """
        Get all TONE3 pinyin for a character.
        Checks database first, falls back to pypinyin.
        """
        if char in self.char_to_pinyin:
            return list(self.char_to_pinyin[char])
        
        # Fallback to pypinyin for unknown characters
        return get_char_pinyin_tone3(char)
    
    def get_all_chars(self) -> Set[str]:
        """Get all known characters."""
        return set(self.char_to_pinyin.keys())
    
    def get_all_words(self) -> Set[str]:
        """Get all known words."""
        return self.words
    
    def add_single_chars_from_pypinyin(self, chars: Set[str]) -> None:
        """
        Add single character pinyin from pypinyin for a set of characters.
        Useful for expanding coverage beyond word bank.
        """
        for char in chars:
            if char not in self.char_to_pinyin:
                pinyins = get_char_pinyin_tone3(char)
                if pinyins:
                    self.char_to_pinyin[char] = set(pinyins)

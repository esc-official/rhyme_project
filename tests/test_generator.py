"""
Tests for Pinyin Sentence Generator
"""

import pytest
import re
from src.pinyin_db import PinyinDatabase, tone_mark_to_tone3, get_char_pinyin_tone3
from src.lattice import WordLattice, LatticeNode


class TestToneConversion:
    """Test tone mark to TONE3 conversion."""
    
    def test_basic_conversion(self):
        assert tone_mark_to_tone3('bào') == 'bao4'
        assert tone_mark_to_tone3('zhà') == 'zha4'
        assert tone_mark_to_tone3('ān') == 'an1'
        assert tone_mark_to_tone3('quán') == 'quan2'
    
    def test_neutral_tone(self):
        result = tone_mark_to_tone3('de')
        assert result == 'de5'
    
    def test_u_umlaut(self):
        assert tone_mark_to_tone3('lǜ') == 'lv4'
        assert tone_mark_to_tone3('nǚ') == 'nv3'


class TestPinyinDatabase:
    """Test pinyin database loading and querying."""
    
    def test_load_word_bank(self, tmp_path):
        # Create temp word bank
        word_bank = tmp_path / "word_bank.txt"
        word_bank.write_text("安全: ān quán\n团队: tuán duì\n", encoding='utf-8')
        
        db = PinyinDatabase()
        db.load_word_bank(str(word_bank))
        
        assert '安全' in db.words
        assert '团队' in db.words
        assert db.get_word_pinyin('安全') == ['an1', 'quan2']
    
    def test_char_pinyin_from_pypinyin(self):
        pinyins = get_char_pinyin_tone3('好')
        assert len(pinyins) > 0
        assert any('hao' in py for py in pinyins)


class TestWordLattice:
    """Test lattice construction."""
    
    def test_lattice_build(self, tmp_path):
        # Setup
        word_bank = tmp_path / "word_bank.txt"
        word_bank.write_text("安全: ān quán\n", encoding='utf-8')
        
        db = PinyinDatabase()
        db.load_word_bank(str(word_bank))
        
        # Build lattice
        patterns = [r"an1", r"quan2"]
        lattice = WordLattice(db)
        lattice.build(patterns)
        
        # Verify
        assert lattice.is_valid()
        nodes = lattice.get_nodes_at(0)
        
        # Should have "安全" as one option
        words = [n.word for n in nodes]
        assert '安全' in words or '安' in words
    
    def test_lattice_no_match(self):
        db = PinyinDatabase()  # Empty database
        patterns = [r"xyz1"]  # Impossible pattern
        
        lattice = WordLattice(db)
        lattice.build(patterns)
        
        # Should likely be invalid (no matches)
        stats = lattice.stats()
        assert stats['total_nodes'] == 0 or not lattice.is_valid()


class TestRegexMatching:
    """Test regex pattern matching."""
    
    def test_basic_patterns(self):
        # Exact match
        assert re.fullmatch(r"an1", "an1")
        
        # Wildcard
        assert re.fullmatch(r".uan.", "quan2")
        assert re.fullmatch(r".uan.", "tuan2")
        
        # Prefix
        assert re.fullmatch(r"di.", "di4")
        assert re.fullmatch(r"di.", "di1")
        
        # Partial wildcard
        assert re.fullmatch(r"shi.*", "shi4")
        assert re.fullmatch(r"shi.*", "shi2")


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

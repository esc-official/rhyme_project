"""
Pinyin Regex Sentence Generator - CLI Entry Point

Usage:
    python main.py --regex "an1,.uan.,di.,yi." --beam-width 10
    python main.py --word-bank data/word_bank.txt --regex-file patterns.txt
"""

import argparse
import json
from pathlib import Path

from src.generator import PinyinSentenceGenerator


def parse_regex_string(regex_str: str) -> list:
    """Parse comma-separated regex patterns."""
    return [r.strip() for r in regex_str.split(',') if r.strip()]


def load_regex_file(filepath: str) -> list:
    """Load regex patterns from file (one per line)."""
    patterns = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#'):
                patterns.append(line)
    return patterns


def main():
    parser = argparse.ArgumentParser(
        description='Generate meaningful Chinese sentences from pinyin regex patterns'
    )
    
    # Input patterns
    pattern_group = parser.add_mutually_exclusive_group(required=True)
    pattern_group.add_argument(
        '--regex', '-r',
        type=str,
        help='Comma-separated regex patterns (TONE3 format), e.g., "an1,.uan.,di."'
    )
    pattern_group.add_argument(
        '--regex-file', '-f',
        type=str,
        help='File with regex patterns (one per line)'
    )
    
    # Data paths
    parser.add_argument(
        '--word-bank', '-w',
        type=str,
        default='data/word_bank.txt',
        help='Path to word bank file (default: data/word_bank.txt)'
    )
    parser.add_argument(
        '--model', '-m',
        type=str,
        default='Qwen/Qwen2.5-1.5B-Instruct',
        help='HuggingFace model name for scoring'
    )
    
    # Search parameters
    parser.add_argument(
        '--beam-width', '-b',
        type=int,
        default=10,
        help='Beam width for search (default: 10)'
    )
    parser.add_argument(
        '--top-k', '-k',
        type=int,
        default=5,
        help='Number of top results to show (default: 5)'
    )
    parser.add_argument(
        '--length-bonus', '-l',
        type=float,
        default=0.1,
        help='Bonus for longer words (default: 0.1)'
    )
    
    # Output options
    parser.add_argument(
        '--greedy', '-g',
        action='store_true',
        help='Use greedy search instead of beam search'
    )
    parser.add_argument(
        '--validate-only', '-v',
        action='store_true',
        help='Only validate patterns, do not generate'
    )
    parser.add_argument(
        '--json', '-j',
        action='store_true',
        help='Output results as JSON'
    )
    
    args = parser.parse_args()
    
    # Load regex patterns
    if args.regex:
        patterns = parse_regex_string(args.regex)
    else:
        patterns = load_regex_file(args.regex_file)
    
    if not patterns:
        print("Error: No regex patterns provided")
        return 1
    
    print(f"Loaded {len(patterns)} regex patterns:")
    for i, p in enumerate(patterns):
        print(f"  [{i}] {p}")
    print()
    
    # Initialize generator
    generator = PinyinSentenceGenerator(
        word_bank_path=args.word_bank if Path(args.word_bank).exists() else None,
        model_name=args.model
    )
    
    # Validate only mode
    if args.validate_only:
        result = generator.validate_patterns(patterns)
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            print(f"Valid path exists: {result['valid']}")
            print(f"Stats: {result['stats']}")
            print("\nPositions:")
            for pos in result['positions']:
                print(f"  [{pos['position']}] {pos['pattern']}: "
                      f"{pos['num_options']} options, "
                      f"samples: {pos['sample_words']}")
        return 0
    
    # Generate sentence
    if args.greedy:
        result = generator.generate_greedy(patterns)
    else:
        result = generator.generate(
            patterns,
            beam_width=args.beam_width,
            length_bonus=args.length_bonus,
            top_k=args.top_k
        )
    
    # Output results
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        if result['success']:
            print("=" * 50)
            print(f"Best Sentence: {result['sentence']}")
            print(f"Score: {result['score']:.4f}")
            print(f"Words: {result['words']}")
            print(f"Pinyin: {' '.join(result['pinyin'])}")
            print("=" * 50)
            
            if result.get('alternatives'):
                print(f"\nAlternatives ({len(result['alternatives'])}):")
                for i, alt in enumerate(result['alternatives'], 1):
                    print(f"  {i}. {alt['sentence']} (score: {alt['score']:.4f})")
        else:
            print(f"Error: {result['error']}")
            if 'stats' in result:
                print(f"Stats: {result['stats']}")
    
    return 0 if result['success'] else 1


if __name__ == '__main__':
    exit(main())

# Pinyin Regex Sentence Generator

Generate meaningful Chinese sentences from pinyin regex patterns using Word Lattice + Beam Search.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```python
from src.generator import PinyinSentenceGenerator

# Initialize generator
generator = PinyinSentenceGenerator(
    word_bank_path="data/word_bank.txt",
    model_name="Qwen/Qwen2.5-1.5B-Instruct"
)

# Define regex patterns (TONE3 format)
constraints = [
    r"an1",
    r".uan.",
    r"di.",
    r"yi.",
    r"mu.",
    r".iao.",
    r"shi.*",
    r".ing."
]

# Generate sentence
result = generator.generate(constraints, beam_width=10)
print(f"Sentence: {result['sentence']}")
print(f"Perplexity: {result['perplexity']}")
```

## CLI

```bash
python main.py --regex "an1,.uan.,di.,yi." --beam-width 10
```

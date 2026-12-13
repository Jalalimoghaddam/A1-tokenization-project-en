"""Load any of the three tokenizers with the same interface."""
from tokenizers import Tokenizer

from src.char_tokenizer import CharTokenizer

TOKENIZER_FILES = {
    "char": "outputs/tokenizers/char_vocab.json",
    "bpe_small": "outputs/tokenizers/bpe_small.json",
    "bpe_large": "outputs/tokenizers/bpe_large.json",
}
EOS_ID = 2  # same ID in all three tokenizers


def load_tokenizer(name):
    """Return (encode function, vocabulary size)."""
    path = TOKENIZER_FILES[name]
    if name == "char":
        tok = CharTokenizer.load(path)
        return tok.encode, tok.vocab_size()
    tok = Tokenizer.from_file(path)
    return (lambda s: tok.encode(s).ids), tok.get_vocab_size()
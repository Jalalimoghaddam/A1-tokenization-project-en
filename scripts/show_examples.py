"""Task 29: show short validation sentences tokenized by all three tokenizers."""
import json

from tokenizers import Tokenizer

from src.data import load_sentences
from src.char_tokenizer import CharTokenizer

N_CANDIDATES = 4
MIN_LEN, MAX_LEN = 30, 60

config = json.load(open("configs/base.json"))
char_tok = CharTokenizer.load("outputs/tokenizers/char_vocab.json")
bpe_small = Tokenizer.from_file("outputs/tokenizers/bpe_small.json")
bpe_large = Tokenizer.from_file("outputs/tokenizers/bpe_large.json")


def pieces_char(s):
    return [char_tok.id_to_char[i] for i in char_tok.encode(s)]


def pieces_bpe(tok, s):
    return [tok.decode([i]) for i in tok.encode(s).ids]


for lang in config["languages"]:
    sentences = load_sentences(config["data_dir"], lang, "valid")
    candidates = [(i, s) for i, s in enumerate(sentences) if MIN_LEN <= len(s) <= MAX_LEN]
    print()
    print("=" * 20, lang, "=" * 20)
    for i, s in candidates[:N_CANDIDATES]:
        print()
        print(f"[valid/{lang}.txt line {i}] ({len(s)} characters)  {s}")
        for name, pieces in [("character", pieces_char(s)),
                             ("small BPE", pieces_bpe(bpe_small, s)),
                             ("large BPE", pieces_bpe(bpe_large, s))]:
            print(f"   {name:<10} ({len(pieces):>3} tokens): " + " | ".join(pieces))
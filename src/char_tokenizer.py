import json

PAD, UNK, EOS = "<pad>", "<unk>", "<eos>"
SPECIALS = [PAD, UNK, EOS]  # IDs 0, 1, 2


class CharTokenizer:
    def __init__(self, id_to_char):
        self.id_to_char = id_to_char
        self.char_to_id = {ch: i for i, ch in enumerate(id_to_char)}
        self.pad_id = self.char_to_id[PAD]
        self.unk_id = self.char_to_id[UNK]
        self.eos_id = self.char_to_id[EOS]

    @classmethod
    def build(cls, sentences):
        """Build the vocabulary from training sentences only."""
        chars = sorted(set("".join(sentences)))
        return cls(SPECIALS + chars)

    def encode(self, text):
        """Text -> list of IDs. Unseen characters become <unk>."""
        return [self.char_to_id.get(ch, self.unk_id) for ch in text]

    def decode(self, ids):
        """List of IDs -> text."""
        return "".join(self.id_to_char[i] for i in ids)

    def vocab_size(self):
        return len(self.id_to_char)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.id_to_char, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))
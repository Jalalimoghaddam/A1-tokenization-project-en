ALLOWED_SPLITS = ["train", "valid", "test"]
ALLOWED_LANGS = ["en", "tr", "zh"]


def load_sentences(data_dir, lang, split, allow_test=False):
    """Read one language and one split, and return a list of sentences.

    The test split is locked: it can only be read with allow_test=True,
    which is used only for the final evaluation.
    """
    assert split in ALLOWED_SPLITS, "Unknown split: " + split
    assert lang in ALLOWED_LANGS, "Unknown language: " + lang
    if split == "test" and not allow_test:
        raise ValueError("Test data is locked. Use allow_test=True only for final evaluation.")

    path = data_dir + "/" + split + "/" + lang + ".txt"
    with open(path, encoding="utf-8") as f:
        sentences = f.read().split("\n")
    if sentences[-1] == "":
        sentences = sentences[:-1]

    print("[load]", split, lang, len(sentences), "sentences from", path)
    return sentences
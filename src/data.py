def load_sentences(data_dir, lang, split):
    """Read one language and one split, and return a list of sentences."""
    path = data_dir + "/" + split + "/" + lang + ".txt"
    with open(path, encoding="utf-8") as f:
        sentences = f.read().split("\n")
    if sentences[-1] == "":
        sentences = sentences[:-1]
    return sentences

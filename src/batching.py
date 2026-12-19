import math

import torch

PAD_ID = 0


def encode_and_pack(sentences, encode, eos_id, chunk_len=257):
    """Encode sentences, add EOS after each, join them, and cut into chunks.

    Chunks overlap by one token, so every token (except the very first)
    is a target exactly once. The last chunk is filled with PAD.
    """
    ids = []
    for s in sentences:
        ids.extend(encode(s))
        ids.append(eos_id)
    step = chunk_len - 1                                  # 256 new targets per chunk
    n_chunks = math.ceil((len(ids) - 1) / step)
    ids += [PAD_ID] * (n_chunks * step + 1 - len(ids))    # pad the end
    chunks = [ids[i * step: i * step + chunk_len] for i in range(n_chunks)]
    return torch.tensor(chunks)                           # (n_chunks, 257)
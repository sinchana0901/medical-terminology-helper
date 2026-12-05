"""Your code. One stub per milestone; build them in order and keep each one small."""

# --- Milestone 1: Curate a small corpus of public domain medical texts (e.g., anatomy, physiology).
# Hint: Curate a small corpus of public domain medical texts (e.g., anatomy, physiology).
from pathlib import Path
import torch
import torch.nn as nn

CORPUS_PATH = Path(__file__).resolve().parent.parent / "data" / "medical_corpus.txt"


def milestone_1() -> str:
    raw_text = CORPUS_PATH.read_text(encoding="utf-8")
    cleaned = raw_text.replace("\r\n", "\n").replace("\r", "\n").strip()
    return cleaned
class BPETokenizer:
    def __init__(self, vocab_size: int = 320):
        self.target_vocab_size = vocab_size
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def _get_pair_counts(self, ids: list[int]) -> dict[tuple[int, int], int]:
        counts: dict[tuple[int, int], int] = {}
        for pair in zip(ids, ids[1:]):
            counts[pair] = counts.get(pair, 0) + 1
        return counts

    def _merge(self, ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
        merged: list[int] = []
        i = 0
        while i < len(ids):
            if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
                merged.append(new_id)
                i += 2
            else:
                merged.append(ids[i])
                i += 1
        return merged

    def train(self, text: str) -> None:
        ids = list(text.encode("utf-8"))
        num_merges = max(0, self.target_vocab_size - 256)
        for i in range(num_merges):
            counts = self._get_pair_counts(ids)
            if not counts:
                break
            best_pair = max(counts, key=counts.get)
            new_id = 256 + i
            ids = self._merge(ids, best_pair, new_id)
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

    def encode(self, text: str) -> list[int]:
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            counts = self._get_pair_counts(ids)
            pair = min(counts, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = self._merge(ids, pair, self.merges[pair])
        return ids

    def decode(self, ids: list[int]) -> str:
        raw_bytes = b"".join(self.vocab[i] for i in ids)
        return raw_bytes.decode("utf-8", errors="replace")


def milestone_2(vocab_size: int = 320, embed_dim: int = 64, context_len: int = 64) -> dict:
    corpus = milestone_1()

    tokenizer = BPETokenizer(vocab_size=vocab_size)
    tokenizer.train(corpus)
    token_ids = tokenizer.encode(corpus)

    sample_ids = torch.tensor(token_ids[:context_len], dtype=torch.long)
    tok_emb = nn.Embedding(tokenizer.vocab_size, embed_dim)
    pos_emb = nn.Embedding(context_len, embed_dim)

    positions = torch.arange(len(sample_ids), dtype=torch.long)
    embeddings = tok_emb(sample_ids) + pos_emb(positions)

    return {
        "tokenizer": tokenizer,
        "token_ids": token_ids,
        "embeddings": embeddings,
        "embed_dim": embed_dim,
        "context_len": context_len,
    }


# --- Milestone 3: Build the causal self-attention mechanism and assemble the transformer block.
# Hint: Build the causal self-attention mechanism and assemble the transformer block.
def milestone_3():  # TODO(milestone 3)
    raise NotImplementedError("TODO(milestone 3)")


# --- Milestone 4: Set up the training loop and train the GPT model on the medical text data.
# Hint: Set up the training loop and train the GPT model on the medical text data.
def milestone_4():  # TODO(milestone 4)
    raise NotImplementedError("TODO(milestone 4)")


# --- Milestone 5: Implement a text generation function to complete medical phrases or definitions.
# Hint: Implement a text generation function to complete medical phrases or definitions.
def milestone_5():  # TODO(milestone 5)
    raise NotImplementedError("TODO(milestone 5)")


# --- Milestone 6: Create a CLI for students to enter partial phrases and get completions.
# Hint: Create a CLI for students to enter partial phrases and get completions.
def milestone_6():  # TODO(milestone 6)
    raise NotImplementedError("TODO(milestone 6)")

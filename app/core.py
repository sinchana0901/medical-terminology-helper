"""Your code. One stub per milestone; build them in order and keep each one small."""

# --- Milestone 1: Curate a small corpus of public domain medical texts (e.g., anatomy, physiology).
# Hint: Curate a small corpus of public domain medical texts (e.g., anatomy, physiology).
from pathlib import Path
import torch
import torch.nn as nn
import math
import torch.nn.functional as F

CORPUS_PATH = Path(__file__).resolve().parent.parent / "data" / "medical_corpus.txt"
CHECKPOINT_PATH = Path(__file__).resolve().parent.parent / "data" / "medical_gpt.pt"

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
class CausalSelfAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, context_len: int, dropout: float = 0.1):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

        mask = torch.triu(torch.ones(context_len, context_len, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal_mask", mask.view(1, 1, context_len, context_len))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each: (B, T, num_heads, head_dim)

        q = q.transpose(1, 2)  # (B, num_heads, T, head_dim)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(self.causal_mask[:, :, :T, :T], float("-inf"))
        weights = self.dropout(F.softmax(scores, dim=-1))

        out = weights @ v  # (B, num_heads, T, head_dim)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, context_len: int, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.attn = CausalSelfAttention(embed_dim, num_heads, context_len, dropout)
        self.ln2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


def milestone_3(embed_dim: int = 64, num_heads: int = 4, context_len: int = 64) -> dict:
    m2 = milestone_2(embed_dim=embed_dim, context_len=context_len)
    x = m2["embeddings"].unsqueeze(0)  # add batch dimension: (1, T, C)

    block = TransformerBlock(embed_dim=embed_dim, num_heads=num_heads, context_len=context_len)
    output = block(x)

    return {
        "block": block,
        "output": output,
        "embed_dim": embed_dim,
        "num_heads": num_heads,
        "context_len": context_len,
    }


# --- Milestone 4: Set up the training loop and train the GPT model on the medical text data.
# Hint: Set up the training loop and train the GPT model on the medical text data.
class MedicalGPT(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        context_len: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.context_len = context_len
        self.tok_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Embedding(context_len, embed_dim)
        self.blocks = nn.Sequential(
            *[TransformerBlock(embed_dim, num_heads, context_len, dropout) for _ in range(num_layers)]
        )
        self.ln_f = nn.LayerNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape
        positions = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(positions)
        x = self.ln_f(self.blocks(x))
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
        return logits, loss


def milestone_4(
    steps: int = 300,
    batch_size: int = 16,
    lr: float = 3e-3,
    embed_dim: int = 64,
    num_heads: int = 4,
    num_layers: int = 2,
    context_len: int = 64,
    save_path: Path = CHECKPOINT_PATH,
) -> dict:
    torch.manual_seed(42)
    m2 = milestone_2(embed_dim=embed_dim, context_len=context_len)
    tokenizer = m2["tokenizer"]
    data = torch.tensor(m2["token_ids"], dtype=torch.long)

    model = MedicalGPT(
        vocab_size=tokenizer.vocab_size,
        embed_dim=embed_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        context_len=context_len,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    losses: list[float] = []
    model.train()
    for _ in range(steps):
        ix = torch.randint(0, len(data) - context_len - 1, (batch_size,))
        x = torch.stack([data[i : i + context_len] for i in ix])
        y = torch.stack([data[i + 1 : i + context_len + 1] for i in ix])

        _, loss = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": {
                "vocab_size": tokenizer.vocab_size,
                "embed_dim": embed_dim,
                "num_heads": num_heads,
                "num_layers": num_layers,
                "context_len": context_len,
            },
            "tokenizer": {
                "target_vocab_size": tokenizer.target_vocab_size,
                "merges": tokenizer.merges,
                "vocab": tokenizer.vocab,
            },
        },
        save_path,
    )

    return {
        "model": model,
        "tokenizer": tokenizer,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "checkpoint_path": str(save_path),
    }


# --- Milestone 5: Implement a text generation function to complete medical phrases or definitions.
# Hint: Implement a text generation function to complete medical phrases or definitions.
def load_checkpoint(checkpoint_path: Path = CHECKPOINT_PATH) -> tuple[MedicalGPT, BPETokenizer]:
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        milestone_4(save_path=checkpoint_path)

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    tokenizer = BPETokenizer(vocab_size=ckpt["tokenizer"]["target_vocab_size"])
    tokenizer.merges = ckpt["tokenizer"]["merges"]
    tokenizer.vocab = ckpt["tokenizer"]["vocab"]

    model = MedicalGPT(**ckpt["config"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, tokenizer


@torch.no_grad()
def milestone_5(
    prompt: str = "Cardiology:",
    max_new_tokens: int = 40,
    temperature: float = 0.8,
    top_k: int = 20,
    checkpoint_path: Path = CHECKPOINT_PATH,
) -> str:
    model, tokenizer = load_checkpoint(checkpoint_path)

    ids = tokenizer.encode(prompt)
    if not ids:
        ids = [ord(" ")]
    idx = torch.tensor([ids], dtype=torch.long)

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.context_len :]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / max(temperature, 1e-5)

        if top_k is not None and top_k < logits.size(-1):
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = float("-inf")

        probs = F.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, next_id), dim=1)

        if tokenizer.decode([next_id.item()]) == "\n":
            break

    return tokenizer.decode(idx[0].tolist()).strip()


# --- Milestone 6: Create a CLI for students to enter partial phrases and get completions.
# Hint: Create a CLI for students to enter partial phrases and get completions.
def milestone_6(
    prompt: str = "Cardiology:",
    max_new_tokens: int = 40,
    temperature: float = 0.8,
    checkpoint_path: Path = CHECKPOINT_PATH,
) -> str:
    return milestone_5(
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        checkpoint_path=checkpoint_path,
    )

"""Your code. One stub per milestone; build them in order and keep each one small."""

# --- Milestone 1: Curate a small corpus of public domain medical texts (e.g., anatomy, physiology).
# Hint: Curate a small corpus of public domain medical texts (e.g., anatomy, physiology).
from pathlib import Path

CORPUS_PATH = Path(__file__).resolve().parent.parent / "data" / "medical_corpus.txt"


def milestone_1() -> str:
    raw_text = CORPUS_PATH.read_text(encoding="utf-8")
    cleaned = raw_text.replace("\r\n", "\n").replace("\r", "\n").strip()
    return cleaned
def milestone_2():  # TODO(milestone 2)
    raise NotImplementedError("TODO(milestone 2)")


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

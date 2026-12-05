"""Your tests. Each milestone in README.md gets one here: write the test first, then make it pass.

They start skipped. Remove the `skip` line as you work on each milestone.
"""
import pytest
import torch
from app.core import milestone_1, milestone_2


# Milestone 1: Curate a small corpus of public domain medical texts (e.g., anatomy, physiology).
def test_milestone_1():
    corpus = milestone_1()

    assert isinstance(corpus, str)
    assert len(corpus) > 1000
    assert "\r" not in corpus

    lowered = corpus.lower()
    for term in ("cardiology", "heart", "blood", "cell"):
        assert term in lowered


# Milestone 2: Implement the byte-pair tokenizer and generate embeddings from the medical corpus.
def test_milestone_2():
    result = milestone_2()

    tokenizer = result["tokenizer"]
    token_ids = result["token_ids"]
    embeddings = result["embeddings"]

    sample = "Cardiology: the study of the heart."
    encoded = tokenizer.encode(sample)
    assert tokenizer.decode(encoded) == sample
    assert tokenizer.vocab_size > 256
    assert len(token_ids) > 100

    assert isinstance(embeddings, torch.Tensor)
    assert embeddings.ndim == 2
    assert embeddings.shape[1] == result["embed_dim"]


# Milestone 3: Build the causal self-attention mechanism and assemble the transformer block.
@pytest.mark.skip(reason="remove this line when you start milestone 3")
def test_milestone_3():
    raise NotImplementedError("write the test for milestone 3")


# Milestone 4: Set up the training loop and train the GPT model on the medical text data.
@pytest.mark.skip(reason="remove this line when you start milestone 4")
def test_milestone_4():
    raise NotImplementedError("write the test for milestone 4")


# Milestone 5: Implement a text generation function to complete medical phrases or definitions.
@pytest.mark.skip(reason="remove this line when you start milestone 5")
def test_milestone_5():
    raise NotImplementedError("write the test for milestone 5")


# Milestone 6: Create a CLI for students to enter partial phrases and get completions.
@pytest.mark.skip(reason="remove this line when you start milestone 6")
def test_milestone_6():
    raise NotImplementedError("write the test for milestone 6")


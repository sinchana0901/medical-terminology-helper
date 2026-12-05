"""Your tests. Each milestone in README.md gets one here: write the test first, then make it pass.

They start skipped. Remove the `skip` line as you work on each milestone.
"""
import pytest
import torch
from app.core import milestone_1, milestone_2, milestone_3, milestone_4, milestone_5, milestone_6
from app.cli import main as cli_main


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
def test_milestone_3():
    result = milestone_3()
    block = result["block"]
    output = result["output"]
    embed_dim = result["embed_dim"]

    assert isinstance(output, torch.Tensor)
    assert output.ndim == 3
    assert output.shape[2] == embed_dim

    # Causality check: changing a future token must not affect earlier token outputs
    block.eval()
    x1 = torch.randn(1, 8, embed_dim)
    x2 = x1.clone()
    x2[0, 5, :] += 10.0  # modify token at index 5

    with torch.no_grad():
        y1 = block(x1)
        y2 = block(x2)

    assert torch.allclose(y1[0, :5], y2[0, :5], atol=1e-5)
    assert not torch.allclose(y1[0, 5:], y2[0, 5:], atol=1e-5)


# Milestone 4: Set up the training loop and train the GPT model on the medical text data.
def test_milestone_4(tmp_path):
    ckpt_path = tmp_path / "test_gpt.pt"
    result = milestone_4(steps=40, batch_size=8, save_path=ckpt_path)

    assert result["final_loss"] < result["initial_loss"]
    assert ckpt_path.exists()
    assert isinstance(result["model"], torch.nn.Module)

# Milestone 5: Implement a text generation function to complete medical phrases or definitions.
# Milestone 5: Implement a text generation function to complete medical phrases or definitions.
def test_milestone_5(tmp_path):
    ckpt_path = tmp_path / "test_gpt.pt"
    milestone_4(steps=30, batch_size=8, save_path=ckpt_path)

    prompt = "Cardiology:"
    completion = milestone_5(prompt=prompt, max_new_tokens=20, checkpoint_path=ckpt_path)

    assert isinstance(completion, str)
    assert completion.startswith(prompt)
    assert len(completion) > len(prompt)

# Milestone 6: Create a CLI for students to enter partial phrases and get completions.
def test_milestone_6(tmp_path, capsys):
    ckpt_path = tmp_path / "test_gpt.pt"
    milestone_4(steps=30, batch_size=8, save_path=ckpt_path)

    result = milestone_6(prompt="Cardiology:", max_new_tokens=15, checkpoint_path=ckpt_path)
    assert isinstance(result, str)
    assert result.startswith("Cardiology:")

    cli_main(["complete", "Cardiology:", "--max-tokens", "15", "--checkpoint", str(ckpt_path)])
    captured = capsys.readouterr()
    assert "Cardiology:" in captured.out


# Medical Terminology Helper

[![Built with askThili](https://ask.thili.ai/api/v1/public/projects/f2qpc8xrbb/badge.svg)](https://ask.thili.ai/b/f2qpc8xrbb)

Medical Terminology Helper is a command-line assistant designed to complete medical phrases and definitions. It is trained on public domain medical texts to reinforce terminology learning for medical students using a GPT model built from scratch.

## What you are building

**Goal.** You will build a command-line assistant that completes medical phrases and definitions, trained on public domain medical texts.

**Done when.** The GPT model is trained from scratch on medical text data and successfully generates coherent completions for partial phrases entered in the CLI.

## Milestones

Tick these off as you go, and commit after each one.

- [ ] **1. Curate a small corpus of public domain medical texts (e.g., anatomy, physiology).**  
      Hint: Curate a small corpus of public domain medical texts (e.g., anatomy, physiology).
- [ ] **2. Implement the byte-pair tokenizer and generate embeddings from the medical corpus.**  
      Hint: Implement the byte-pair tokenizer and generate embeddings from the medical corpus.
- [ ] **3. Build the causal self-attention mechanism and assemble the transformer block.**  
      Hint: Build the causal self-attention mechanism and assemble the transformer block.
- [ ] **4. Set up the training loop and train the GPT model on the medical text data.**  
      Hint: Set up the training loop and train the GPT model on the medical text data.
- [ ] **5. Implement a text generation function to complete medical phrases or definitions.**  
      Hint: Implement a text generation function to complete medical phrases or definitions.
- [ ] **6. Create a CLI for students to enter partial phrases and get completions.**  
      Hint: Create a CLI for students to enter partial phrases and get completions.

## Run it

You need Python 3.12 and git.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then choose a model; see the comments inside
python -m app.cli hello
pytest
```

Your work goes in `app/core.py` (one stub per milestone) and `tests/test_core.py`. The first tests pass already; they
check the plumbing.

## Settings and secrets

Model settings live in `.env`, which is ignored by git. **Never commit `.env` or paste a key into code.** If a key ever
reaches GitHub, treat it as leaked and make a new one.

## Stretch ideas

- Fine-tune the model on flashcard-style Q&A datasets.
- Add support for adjustable generation temperature in the CLI.
- Export training loss metrics to a simple log file.

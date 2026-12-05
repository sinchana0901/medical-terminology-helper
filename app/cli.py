"""Command-line entry point: `python -m app.cli --help`."""
import argparse
from pathlib import Path

from app.core import CHECKPOINT_PATH, milestone_4, milestone_6


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="medical-terminology-helper",
        description="Medical students get a command-line assistant completing medical phrases and definitions, trained on public domain medical texts to reinforce terminology learning.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("hello", help="check that everything is wired up")

    train_p = sub.add_parser("train", help="train the GPT model on the medical corpus")
    train_p.add_argument("--steps", type=int, default=300, help="number of training steps")
    train_p.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PATH, help="checkpoint output path")

    comp_p = sub.add_parser("complete", help="complete a partial medical phrase or definition")
    comp_p.add_argument("prompt", type=str, help="partial medical phrase to complete")
    comp_p.add_argument("--max-tokens", type=int, default=40, help="maximum new tokens to generate")
    comp_p.add_argument("--temperature", type=float, default=0.8, help="sampling temperature")
    comp_p.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PATH, help="checkpoint path")

    inter_p = sub.add_parser("interactive", help="start an interactive medical phrase completion session")
    inter_p.add_argument("--max-tokens", type=int, default=40, help="maximum new tokens to generate")
    inter_p.add_argument("--temperature", type=float, default=0.8, help="sampling temperature")
    inter_p.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PATH, help="checkpoint path")

    args = parser.parse_args(argv)

    if args.command == "hello":
        print("Medical Terminology Helper is ready. Open README.md for your milestones.")
    elif args.command == "train":
        result = milestone_4(steps=args.steps, save_path=args.checkpoint)
        print(
            f"Training complete! Loss: {result['initial_loss']:.4f} -> {result['final_loss']:.4f}\n"
            f"Saved checkpoint to {result['checkpoint_path']}"
        )
    elif args.command == "complete":
        output = milestone_6(
            prompt=args.prompt,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            checkpoint_path=args.checkpoint,
        )
        print(output)
    elif args.command == "interactive":
        print("Medical Terminology Helper (type 'quit' or 'exit' to stop)")
        while True:
            try:
                prompt = input("\nEnter partial medical phrase> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not prompt or prompt.lower() in {"quit", "exit"}:
                break
            output = milestone_6(
                prompt=prompt,
                max_new_tokens=args.max_tokens,
                temperature=args.temperature,
                checkpoint_path=args.checkpoint,
            )
            print(output)


if __name__ == "__main__":
    main()
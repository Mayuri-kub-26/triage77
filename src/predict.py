"""Small CLI: route one or more support messages.

Examples:
    python -m src.predict "My card has not arrived yet"
    python -m src.predict --file tickets.txt
    python -m src.predict --model Mayuri-kub-26/banking77-minilm-router "I was charged twice"
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .router import DEFAULT_MODEL, TicketRouter


def main() -> None:
    parser = argparse.ArgumentParser(description="Route banking support tickets to one of 77 intents.")
    parser.add_argument("texts", nargs="*", help="Ticket text. Omit and use --file for a text file.")
    parser.add_argument("--file", type=Path, help="UTF-8 text file with one ticket per line.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Local model folder or Hugging Face repo id.")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--json", action="store_true", help="Print JSON instead of a compact table.")
    args = parser.parse_args()

    texts = list(args.texts)
    if args.file:
        texts += [line.strip() for line in args.file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not texts:
        texts = [line.strip() for line in sys.stdin if line.strip()]
    if not texts:
        parser.error("No ticket text supplied.")

    router = TicketRouter(args.model)
    results = router.predict(texts, top_k=args.top_k)
    if args.json:
        print(json.dumps(results, indent=2, ensure_ascii=False))
        return
    for r in results:
        alts = ", ".join(f"{t['label']} ({t['confidence']:.2f})" for t in r["top_k"][1:])
        print(f"[{r['route']}] {r['label']}  conf={r['confidence']:.3f}")
        print(f"  text: {r['text']}")
        if alts:
            print(f"  next: {alts}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Load Russian news classification from Hugging Face → data/hf/hf_dataset.csv."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

# data-silence/rus_news_classifier README mapping
RUS_NEWS_LABELS: dict[int, str] = {
    0: "climate",
    1: "conflicts",
    2: "culture",
    3: "economy",
    4: "gloss",
    5: "health",
    6: "politics",
    7: "science",
    8: "society",
    9: "sports",
    10: "travel",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument(
        "--dataset",
        default="data-silence/rus_news_classifier",
        help="HF dataset id",
    )
    parser.add_argument(
        "--splits",
        default="train,test",
        help="Comma-separated splits to concatenate (default: train,test)",
    )
    parser.add_argument(
        "--max-rows-per-split",
        type=int,
        default=None,
        help="Optional cap per split for quick tests",
    )
    args = parser.parse_args()

    try:
        from datasets import load_dataset
        import pandas as pd
    except ImportError:
        print("error: pip install datasets pandas", file=sys.stderr)
        return 1

    root = (args.project_root or Path.cwd()).resolve()
    out_dir = root / "data" / "hf"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "hf_dataset.csv"

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    frames: list = []
    now = datetime.now(timezone.utc).isoformat()

    for sp in splits:
        ds = load_dataset(args.dataset, split=sp)
        if args.max_rows_per_split is not None:
            ds = ds.select(range(min(args.max_rows_per_split, len(ds))))
        texts = ds["news"]
        raw_labels = ds["labels"]
        labels = [RUS_NEWS_LABELS.get(int(x), str(x)) for x in raw_labels]
        frames.append(
            pd.DataFrame(
                {
                    "text": texts,
                    "label": labels,
                    "source": "hf",
                    "collected_at": now,
                }
            )
        )

    df = pd.concat(frames, ignore_index=True)
    df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"Wrote {len(df)} rows → {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

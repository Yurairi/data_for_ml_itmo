#!/usr/bin/env python3
"""Build Label Studio JSON (+ minimal labeling config XML)."""

from __future__ import annotations

import argparse
import html
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from annotate_common import labeled_dir, load_csv, project_root


def _row_to_ls_task(
    row: pd.Series,
    text_column: str,
    model_version: str,
    prediction_label: str | None,
    score: float | None,
) -> dict:
    data = {text_column: str(row.get(text_column, "") or "")}
    for col in ("source", "collected_at"):
        if col in row.index and pd.notna(row[col]):
            data[col] = row[col]
    task: dict = {"data": data}
    if prediction_label and score is not None:
        task["predictions"] = [
            {
                "model_version": model_version,
                "score": float(score),
                "result": [
                    {
                        "from_name": "label",
                        "to_name": "text",
                        "type": "choices",
                        "value": {"choices": [prediction_label]},
                    }
                ],
            }
        ]
    return task


def _default_xml(choices: list[str]) -> str:
    opts = "".join(f'<Choice value="{html.escape(c, quote=True)}"/>' for c in choices)
    return f"""<View>
  <Text name="text" value="$text"/>
  <Choices name="label" toName="text" choice="single" showInLine="true">
    {opts}
  </Choices>
</View>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Label Studio tasks JSON (+ XML config).")
    parser.add_argument("--input", type=Path, default=None, help="auto_labeled_dataset.csv")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--high-confidence-sample-rate", type=float, default=0.1, help="Random QC from high-conf.")
    parser.add_argument("--review-csv", type=Path, default=None, help="If set, export these rows (e.g. human_review_queue).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-tasks",
        type=int,
        default=0,
        help="If >0, randomly subsample to at most this many tasks (after selection).",
    )
    parser.add_argument(
        "--model-version",
        default="",
        help="Override model_version in predictions (default: from auto_annotate_meta.json).",
    )
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    root = project_root()
    inp = args.input or (labeled_dir() / "auto_labeled_dataset.csv")
    if not Path(inp).is_absolute():
        inp = root / inp

    df = load_csv(inp)
    meta_path = labeled_dir() / "auto_annotate_meta.json"
    model_version = args.model_version
    if not model_version and meta_path.exists():
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        model_version = str(meta.get("model_used", "autoannotator"))
    if not model_version:
        model_version = "autoannotator"

    if args.review_csv:
        rc = Path(args.review_csv)
        if not rc.is_absolute():
            rc = root / rc
        pick = load_csv(rc)
        if args.text_column not in pick.columns:
            if "text" in pick.columns:
                pick = pick.rename(columns={"text": args.text_column})
            else:
                raise SystemExit(f"review CSV must contain {args.text_column!r} or 'text'")
    else:
        if "confidence" not in df.columns:
            raise SystemExit("Input must include confidence column or pass --review-csv.")
        low = df["confidence"] < args.threshold
        empty = df["auto_label"].isna() if "auto_label" in df.columns else pd.Series(True, index=df.index)
        need = low | empty
        high_pool = df[~need]
        n_qc = max(1, int(len(high_pool) * args.high_confidence_sample_rate)) if len(high_pool) else 0
        qc_idx = (
            high_pool.sample(n=min(n_qc, len(high_pool)), random_state=args.seed).index.tolist()
            if n_qc
            else []
        )
        pick = pd.concat([df.loc[df.index[need]], df.loc[qc_idx]], axis=0).drop_duplicates()

    if args.max_tasks > 0 and len(pick) > args.max_tasks:
        pick = pick.sample(n=args.max_tasks, random_state=args.seed)

    tasks = []
    for _, row in pick.iterrows():
        al = row["auto_label"] if "auto_label" in row.index else None
        cf = row["confidence"] if "confidence" in row.index else None
        pl = str(al).strip() if pd.notna(al) and str(al).strip() and str(al).lower() != "nan" else None
        sc = float(cf) if pd.notna(cf) else None
        tasks.append(_row_to_ls_task(row, args.text_column, model_version, pl, sc))

    out_dir = labeled_dir()
    json_path = out_dir / "labelstudio_export.json"
    xml_path = out_dir / "labelstudio_config.xml"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(tasks, f, ensure_ascii=False, indent=2)

    spec_path = out_dir / "annotation_specification.json"
    choices: list[str] = []
    if spec_path.exists():
        with open(spec_path, encoding="utf-8") as f:
            spec = json.load(f)
        choices = [c["name"] for c in spec.get("classes", []) if c.get("name")]
    if not choices and "auto_label" in df.columns:
        choices = sorted(df["auto_label"].dropna().astype(str).unique().tolist())
    if not choices:
        choices = ["class_a", "class_b"]

    xml_path.write_text(_default_xml(choices), encoding="utf-8")

    print(f"Wrote {json_path} ({len(tasks)} tasks)")
    print(f"Wrote {xml_path}")


if __name__ == "__main__":
    main()

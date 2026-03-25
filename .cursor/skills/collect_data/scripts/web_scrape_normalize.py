#!/usr/bin/env python3
"""Fetch Russian news headlines from Lenta RSS → data/web/web_dataset.csv."""

from __future__ import annotations

import argparse
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

# Lenta <category> (Russian) → rus_news_classifier label names
LENTA_CATEGORY_TO_LABEL: dict[str, str] = {
    "политика": "politics",
    "экономика": "economy",
    "спорт": "sports",
    "наука и техника": "science",
    "культура": "culture",
    "мир": "conflicts",
    "россия": "society",
    "общество": "society",
    "здоровье": "health",
    "путешествия": "travel",
    "интернет и сми": "gloss",
    "среда обитания": "climate",
    "армия и оружие": "conflicts",
    "космос": "science",
    "медиа": "gloss",
    "события": "society",
    "бизнес": "economy",
    "технологии": "science",
    "недвижимость": "economy",
    "авто": "society",
}


def fetch_rss(url: str, timeout: int = 25) -> bytes:
    req = Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; data-collection-bot/1.0)"})
    with urlopen(req, timeout=timeout) as resp:
        return resp.read()


def parse_items(xml_bytes: bytes, default_label: str) -> list[tuple[str, str]]:
    root = ET.fromstring(xml_bytes)
    channel = root.find("channel")
    if channel is None:
        return []
    rows: list[tuple[str, str]] = []
    for item in channel.findall("item"):
        title_el = item.find("title")
        if title_el is None or not title_el.text:
            continue
        text = title_el.text.strip()
        if not text:
            continue
        cat_el = item.find("category")
        label = default_label
        if cat_el is not None and cat_el.text:
            key = cat_el.text.strip().lower()
            label = LENTA_CATEGORY_TO_LABEL.get(key, default_label)
        rows.append((text, label))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument(
        "--rss-urls",
        default="https://lenta.ru/rss/news,https://lenta.ru/rss/articles",
        help="Comma-separated RSS URLs",
    )
    parser.add_argument("--max-per-feed", type=int, default=12, help="Max items per feed")
    parser.add_argument("--delay-sec", type=float, default=1.5, help="Pause between HTTP requests")
    parser.add_argument(
        "--default-label",
        default="society",
        help="Label when RSS category is unknown",
    )
    args = parser.parse_args()

    try:
        import pandas as pd
    except ImportError:
        print("error: pip install pandas", file=sys.stderr)
        return 1

    root = (args.project_root or Path.cwd()).resolve()
    out_dir = root / "data" / "web"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "web_dataset.csv"

    urls = [u.strip() for u in args.rss_urls.split(",") if u.strip()]
    collected: list[tuple[str, str]] = []
    now = datetime.now(timezone.utc).isoformat()

    for i, url in enumerate(urls):
        if i:
            time.sleep(args.delay_sec)
        try:
            raw = fetch_rss(url)
        except Exception as e:
            print(f"warning: skip {url}: {e}", file=sys.stderr)
            continue
        items = parse_items(raw, args.default_label)[: args.max_per_feed]
        collected.extend(items)

    if not collected:
        print("error: no web rows collected", file=sys.stderr)
        return 2

    df = pd.DataFrame(
        {
            "text": [t for t, _ in collected],
            "label": [l for _, l in collected],
            "source": "web",
            "collected_at": now,
        }
    )
    df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"Wrote {len(df)} rows → {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

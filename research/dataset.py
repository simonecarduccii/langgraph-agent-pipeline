"""Fixed, seeded subset of HotpotQA (distractor, validation split) for evaluation.

Source: HotpotQA (Yang et al., EMNLP 2018), https://hotpotqa.github.io/, licence
CC BY-SA 4.0, read through the Hugging Face datasets-server API for
``hotpotqa/hotpot_qa``. Only id, question, answer, type, level and the titles of
the gold supporting articles are kept; the downloaded file lives in ``data/``,
which is git-ignored. Re-download with::

    python -m research.dataset

Two disjoint splits are drawn with a fixed seed: ``dev`` (used while writing the
prompts) and ``test`` (held out: only used for the reported numbers).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import urllib.parse
from pathlib import Path
from typing import Any, TypedDict

from research.http import FetchError, PoliteFetcher

ROWS_API = "https://datasets-server.huggingface.co/rows"
DATASET, CONFIG, SPLIT = "hotpotqa/hotpot_qa", "distractor", "validation"
TOTAL_ROWS = 7405
SEED = 2026
DEV_SIZE, TEST_SIZE = 10, 100
# The first 40 rows are the original subset (10 dev + 30 test); larger subsets append
# rows drawn with ``seed + 1`` from the rest, so earlier questions keep their split.
BASE_SIZE = 40
DEFAULT_PATH = Path("data/hotpotqa/subset.json")


class Question(TypedDict):
    """One multi-hop question with its known answer."""

    id: str
    question: str
    answer: str
    type: str  # bridge | comparison
    level: str
    supporting_titles: list[str]


def sample_offsets(total: int, size: int, seed: int) -> list[int]:
    """Row offsets of the subset: a seeded sample without replacement, stable when it grows."""
    base = random.Random(seed).sample(range(total), min(size, BASE_SIZE, total))
    if size <= len(base):
        return base[:size]
    taken = set(base)
    rest = [o for o in range(total) if o not in taken]
    return base + random.Random(seed + 1).sample(rest, size - len(base))


def fetch_raw_row(fetcher: PoliteFetcher, offset: int) -> tuple[dict[str, Any], int]:
    """Fetch one full row (context included); return it and the split size."""
    params = {"dataset": DATASET, "config": CONFIG, "split": SPLIT, "offset": offset, "length": 1}
    body = fetcher.get(f"{ROWS_API}?{urllib.parse.urlencode(params)}", kind="api")
    try:
        data = json.loads(body)
        return dict(data["rows"][0]["row"]), int(data["num_rows_total"])
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise FetchError(f"unexpected datasets-server payload at offset {offset}") from exc


def fetch_row(fetcher: PoliteFetcher, offset: int) -> tuple[Question, int]:
    """Fetch one row; return it and the split size reported by the server."""
    row, total = fetch_raw_row(fetcher, offset)
    try:
        titles = list(dict.fromkeys(row["supporting_facts"]["title"]))
        question = Question(
            id=str(row["id"]),
            question=str(row["question"]),
            answer=str(row["answer"]),
            type=str(row["type"]),
            level=str(row["level"]),
            supporting_titles=[str(t) for t in titles],
        )
        return question, total
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise FetchError(f"unexpected datasets-server payload at offset {offset}") from exc


def download(
    fetcher: PoliteFetcher,
    path: str | Path = DEFAULT_PATH,
    *,
    dev_size: int = DEV_SIZE,
    test_size: int = TEST_SIZE,
    seed: int = SEED,
) -> dict[str, Any]:
    """Download the subset and write it to ``path`` (JSON)."""
    offsets = sample_offsets(TOTAL_ROWS, dev_size + test_size, seed)
    rows = []
    for offset in offsets:
        row, total = fetch_row(fetcher, offset)
        if total != TOTAL_ROWS:
            raise FetchError(f"split has {total} rows, expected {TOTAL_ROWS}: dataset changed")
        rows.append(row)
    subset = {
        "source": f"https://huggingface.co/datasets/{DATASET} ({CONFIG}, {SPLIT})",
        "licence": "CC BY-SA 4.0",
        "seed": seed,
        "offsets": offsets,
        "dev": rows[:dev_size],
        "test": rows[dev_size:],
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(subset, ensure_ascii=False, indent=1), encoding="utf-8")
    return subset


def load(path: str | Path = DEFAULT_PATH, split: str = "test") -> list[Question]:
    """Load one split of a downloaded subset."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"{target} not found: run `python -m research.dataset` first")
    data = json.loads(target.read_text(encoding="utf-8"))
    if split not in ("dev", "test"):
        raise ValueError(f"split must be 'dev' or 'test', got {split!r}")
    questions: list[Question] = data[split]
    return questions


def main(argv: list[str] | None = None) -> int:
    """Command line: download the fixed subset."""
    parser = argparse.ArgumentParser(prog="python -m research.dataset", description=__doc__)
    parser.add_argument("--out", default=str(DEFAULT_PATH))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--dev", type=int, default=DEV_SIZE)
    parser.add_argument("--test", type=int, default=TEST_SIZE)
    args = parser.parse_args(argv)
    try:
        subset = download(
            PoliteFetcher(), args.out, dev_size=args.dev, test_size=args.test, seed=args.seed
        )
    except FetchError as exc:
        print(f"download failed: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {len(subset['dev'])} dev + {len(subset['test'])} test questions to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

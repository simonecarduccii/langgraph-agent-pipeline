"""Labelled claims for the verifier, built from HotpotQA supporting facts, and its evaluation.

Every HotpotQA row lists the sentences ("supporting facts") that answer its
question, inside the paragraphs they come from. From each row we take:

* one **supported** claim: a supporting sentence, with its own paragraph as evidence;
* one **unsupported** claim, made by a perturbation (cycling over the types that apply):
  ``number`` (a number in the sentence is changed), ``swap_inside`` (a name is
  replaced by another name that occurs in the same paragraph, so word matching
  cannot catch it), ``swap_outside`` (a name is replaced by the title of a
  distractor paragraph) or ``wrong_evidence`` (the true sentence checked against
  a distractor paragraph).

Rows are drawn with their own seed and never overlap the question-answering subset.
The first 20 rows are ``dev`` (looked at while writing the prompt), the rest
``test``. Data goes to ``data/verifier/claims.json`` (git-ignored)::

    python -m research.verifier_eval build          # download and build the set
    python -m research.verifier_eval run --split test

The report compares the first verifier (one free-form LLM judgement), stage 1
alone, and the two-stage verifier: precision and recall of "supported" (with
bootstrap 95% intervals), rejection rate per perturbation, LLM calls, and how
often the reason agrees with the outcome.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TypedDict

from research.agents import Meter
from research.dataset import BASE_SIZE, SEED, TOTAL_ROWS, fetch_raw_row, sample_offsets
from research.http import FetchError, PoliteFetcher
from research.llm import DEFAULT_REFERENCE, ChatLLM, OllamaChat
from research.stats import bootstrap
from research.verifier import (
    Check,
    anchor_check,
    check_claim,
    grounded,
    legacy_check,
    make_check,
)

CLAIMS_SEED = 4242
ROWS = 80
DEV_ROWS = 20
DEFAULT_CLAIMS = Path("data/verifier/claims.json")
DEFAULT_SUMMARY = Path("eval/verifier_results.json")
PERTURBATIONS = ("number", "swap_inside", "swap_outside", "wrong_evidence")
SYSTEMS = ("legacy", "anchors_only", "two_stage")

_SPAN = re.compile(
    r"\b[A-Z][\w'’.\-]*(?:\s+(?:of|the|de|di|da|del|von|van|y|and|&)?\s*[A-Z][\w'’.\-]*)*"  # noqa: RUF001
)
_YEARLIKE = re.compile(r"\b\d{1,4}\b")
SKIP = frozenset({"He", "She", "It", "They", "The", "This", "His", "Her", "In", "A", "An", "On"})


class LabelledClaim(TypedDict):
    """One claim with its evidence and the correct verdict."""

    id: str
    split: str
    claim: str
    evidence: str
    subject: str
    label: bool
    kind: str  # "original" or a perturbation


def spans(text: str) -> list[str]:
    """Capitalised name spans, without pronouns and articles at sentence start."""
    found = []
    for match in _SPAN.finditer(text):
        span = match.group(0).strip(" .")
        if len(span) >= 3 and span not in SKIP:
            found.append(span)
    return list(dict.fromkeys(found))


def perturb(  # noqa: PLR0911 - one early return per perturbation type
    kind: str, sentence: str, paragraph: str, distractors: list[tuple[str, str]], rng: random.Random
) -> tuple[str, str] | None:
    """Return ``(claim, evidence)`` for a perturbation, or None if it does not apply."""
    if kind == "number":
        nums = _YEARLIKE.findall(sentence)
        if not nums:
            return None
        old = rng.choice(nums)
        new = str(int(old) + rng.choice([-7, -3, -2, 2, 3, 5, 11]))
        if new == old or int(new) < 0:
            return None
        return re.sub(rf"\b{old}\b", new, sentence, count=1), paragraph
    if kind == "swap_inside":
        mine = spans(sentence)
        others = [s for s in spans(paragraph) if s not in mine and s not in sentence]
        if not mine or not others:
            return None
        return sentence.replace(rng.choice(mine), rng.choice(others), 1), paragraph
    if kind == "swap_outside":
        mine = spans(sentence)
        titles = [t for t, _ in distractors if t not in paragraph]
        if not mine or not titles:
            return None
        return sentence.replace(rng.choice(mine), rng.choice(titles), 1), paragraph
    if not distractors:
        return None
    return sentence, rng.choice(distractors)[1]


def claims_from_row(row: dict[str, Any], index: int, rng: random.Random) -> list[LabelledClaim]:
    """One supported and one perturbed claim from a HotpotQA row."""
    context = row["context"]
    paragraphs = {
        str(t): [str(s).strip() for s in sents]
        for t, sents in zip(context["title"], context["sentences"], strict=True)
    }
    support = list(
        zip(row["supporting_facts"]["title"], row["supporting_facts"]["sent_id"], strict=True)
    )
    gold_titles = {t for t, _ in support}
    distractors = [(t, " ".join(s)) for t, s in paragraphs.items() if t not in gold_titles]
    for title, sent_id in support:
        sents = paragraphs.get(str(title), [])
        if sent_id < len(sents) and len(sents[sent_id].split()) >= 6:
            break
    else:
        return []
    sentence, paragraph = sents[sent_id], " ".join(sents)
    split = "dev" if index < DEV_ROWS else "test"
    base = LabelledClaim(
        id=f"{row['id']}:orig",
        split=split,
        claim=sentence,
        evidence=paragraph,
        subject=str(title),
        label=True,
        kind="original",
    )
    order = (
        PERTURBATIONS[index % len(PERTURBATIONS) :] + PERTURBATIONS[: index % len(PERTURBATIONS)]
    )
    for kind in order:
        made = perturb(kind, sentence, paragraph, distractors, rng)
        if made and (made[0] != sentence or kind == "wrong_evidence"):
            claim, evidence = made
            neg = LabelledClaim(
                id=f"{row['id']}:{kind}",
                split=split,
                claim=claim,
                evidence=evidence,
                subject=str(title),
                label=False,
                kind=kind,
            )
            return [base, neg]
    return [base]


def claim_offsets(rows: int = ROWS) -> list[int]:
    """Row offsets for the claim set, disjoint from the question-answering subset."""
    used = set(sample_offsets(TOTAL_ROWS, BASE_SIZE + 200, SEED))
    rng = random.Random(CLAIMS_SEED)
    return rng.sample([o for o in range(TOTAL_ROWS) if o not in used], rows)


def build(
    fetcher: PoliteFetcher, path: str | Path = DEFAULT_CLAIMS, rows: int = ROWS
) -> list[LabelledClaim]:
    """Download the rows and write the labelled claims."""
    rng = random.Random(CLAIMS_SEED)
    items: list[LabelledClaim] = []
    for index, offset in enumerate(claim_offsets(rows)):
        row, _ = fetch_raw_row(fetcher, offset)
        try:
            items.extend(claims_from_row(row, index, rng))
        except (KeyError, TypeError, ValueError) as exc:
            raise FetchError(f"unexpected row at offset {offset}: {exc}") from exc
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": "HotpotQA distractor validation (CC BY-SA 4.0), supporting facts",
        "seed": CLAIMS_SEED,
        "items": items,
    }
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    return items


def reason_agrees(check: Check, evidence: str) -> bool:
    """Return True if the reason states the verdict's outcome (and quotes the source)."""
    positive = check.reason.startswith(("Supported", "Confermata"))
    if check.supported != positive:
        return False
    return not check.supported or grounded(check.quote, evidence)


def run_system(system: str, item: LabelledClaim, llm: ChatLLM, reference: str) -> dict[str, Any]:
    """Verify one labelled claim with one verifier variant."""
    meter = Meter("verifier", llm, reference)
    if system == "legacy":
        check = legacy_check(meter, item["claim"], item["evidence"])
    elif system == "anchors_only":
        failed = anchor_check(item["claim"], item["evidence"], strict=True)
        check = (
            make_check(failed[0], "anchors", detail=failed[1])
            if failed
            else make_check("supports", "anchors", quote=item["evidence"])
        )
    else:
        check = check_claim(
            meter,
            item["claim"],
            evidence=item["evidence"],
            full_text=item["evidence"],
            subject=item["subject"],
            strict=True,  # claims and HotpotQA paragraphs are both English
        )
    step = meter.record()
    return {
        "id": item["id"],
        "kind": item["kind"],
        "label": item["label"],
        "predicted": check.supported,
        "relation": check.relation,
        "stage": check.stage,
        "reason": check.reason,
        "reason_agrees": reason_agrees(check, item["evidence"]) if system != "legacy" else None,
        "llm_calls": step["llm_calls"],
        "seconds": step["seconds"],
    }


def _precision(rs: Sequence[dict[str, Any]]) -> float:
    accepted = [r for r in rs if r["predicted"]]
    return sum(r["label"] for r in accepted) / len(accepted) if accepted else 0.0


def _recall(rs: Sequence[dict[str, Any]]) -> float:
    positives = [r for r in rs if r["label"]]
    return sum(r["predicted"] for r in positives) / len(positives) if positives else 0.0


def _accuracy(rs: Sequence[dict[str, Any]]) -> float:
    return sum(r["predicted"] == r["label"] for r in rs) / len(rs) if rs else 0.0


METRICS: dict[str, Callable[[Sequence[dict[str, Any]]], float]] = {
    "precision_supported": _precision,
    "recall_supported": _recall,
    "accuracy": _accuracy,
}


def summarize(records: list[dict[str, Any]], samples: int = 2000) -> dict[str, Any]:
    """Metrics of one verifier variant over its records."""
    if not records:
        return {"claims": 0}
    out: dict[str, Any] = {"claims": len(records)}
    for name, metric in METRICS.items():
        value, low, high = bootstrap(records, metric, samples=samples)
        out[name] = [round(value, 4), round(low, 4), round(high, 4)]
    rejected: dict[str, list[bool]] = defaultdict(list)
    for r in records:
        rejected[r["kind"]].append(not r["predicted"])
    out["rejection_rate_by_kind"] = {
        kind: round(sum(v) / len(v), 4) for kind, v in sorted(rejected.items())
    }
    agree = [r["reason_agrees"] for r in records if r["reason_agrees"] is not None]
    out["reason_agrees_with_outcome"] = round(sum(agree) / len(agree), 4) if agree else None
    out["llm_calls_per_claim"] = round(sum(r["llm_calls"] for r in records) / len(records), 3)
    out["seconds_per_claim"] = round(sum(r["seconds"] for r in records) / len(records), 3)
    return out


def evaluate(
    items: list[LabelledClaim],
    llm: ChatLLM,
    *,
    systems: Sequence[str] = SYSTEMS,
    reference: str = DEFAULT_REFERENCE,
    samples: int = 2000,
    on_record: Callable[[str, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run every verifier variant on every item; return summary and records."""
    records: dict[str, list[dict[str, Any]]] = {}
    for system in systems:
        if system not in SYSTEMS:
            raise ValueError(f"unknown verifier {system!r}; choose from {SYSTEMS}")
        records[system] = []
        for item in items:
            record = run_system(system, item, llm, reference)
            records[system].append(record)
            if on_record:
                on_record(system, record)
    return {
        "summary": {system: summarize(rs, samples) for system, rs in records.items()},
        "records": records,
    }


def load(path: str | Path = DEFAULT_CLAIMS, split: str = "test") -> list[LabelledClaim]:
    """Load one split of the labelled claims."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"{target} not found: run `python -m research.verifier_eval build`")
    items: list[LabelledClaim] = json.loads(target.read_text(encoding="utf-8"))["items"]
    return [i for i in items if split == "all" or i["split"] == split]


def main(argv: list[str] | None = None, llm: ChatLLM | None = None) -> int:
    """Command line: ``build`` the set or ``run`` the evaluation."""
    parser = argparse.ArgumentParser(prog="python -m research.verifier_eval")
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", default=str(DEFAULT_CLAIMS))
    b.add_argument("--rows", type=int, default=ROWS)
    r = sub.add_parser("run")
    r.add_argument("--claims", default=str(DEFAULT_CLAIMS))
    r.add_argument("--split", default="test", choices=["dev", "test", "all"])
    r.add_argument("--systems", default=",".join(SYSTEMS))
    r.add_argument("--out", default=str(DEFAULT_SUMMARY))
    r.add_argument("--details", default="runs/verifier_eval_details.json")
    r.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args(argv)
    if args.command == "build":
        try:
            items = build(PoliteFetcher(), args.out, args.rows)
        except FetchError as exc:
            print(f"build failed: {exc}", file=sys.stderr)
            return 1
        kinds: dict[str, int] = defaultdict(int)
        for item in items:
            kinds[item["kind"]] += 1
        print(f"wrote {len(items)} labelled claims to {args.out}: {dict(kinds)}")
        return 0
    items = load(args.claims, args.split)
    if llm is None:
        ollama = OllamaChat()
        if not ollama.is_available():
            print(f"Ollama model {ollama.model!r} not reachable", file=sys.stderr)
            return 2
        llm = ollama
    start = time.perf_counter()
    result = evaluate(
        items,
        llm,
        systems=[s.strip() for s in args.systems.split(",") if s.strip()],
        samples=args.bootstrap,
        on_record=lambda system, rec: print(
            f"[{system}] {rec['kind']:<14} label={rec['label']!s:<5} -> {rec['predicted']}",
            flush=True,
        ),
    )
    summary = {
        "dataset": "HotpotQA supporting facts + perturbations (research/verifier_eval.py)",
        "split": args.split,
        "model": llm.model,
        "minutes": round((time.perf_counter() - start) / 60, 1),
        "verifiers": result["summary"],
    }
    for path, payload in ((args.out, summary), (args.details, result["records"])):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", "utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

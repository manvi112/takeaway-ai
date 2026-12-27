"""Grade the labelled answers with the judge, and compare it against the hand labels.

It reads data/retrieval/human_labels.json, which holds the answers exactly as they were
produced by one saved run. Judging that file rather than calling /ask again is deliberate:
the labels are verdicts on those exact sentences, and the model words things differently
every run, so a fresh run would mean comparing the judge's verdicts on new answers against
labels written for old ones.

Usage: uv run python -m scripts.run_judge
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

from app.llm import build_provider
from scripts.judge import PROMPT_VERSION, Judge, JudgingError

LABELS_PATH = Path("data") / "retrieval" / "human_labels.json"
RUNS_DIR = Path("eval_runs")


def load_labels(path: Path = LABELS_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def substring_verdicts(run_name: str) -> dict[str, bool | None]:
    """What key_fact_found said about the same answers, for a side-by-side comparison."""
    path = RUNS_DIR / run_name
    if not path.exists():
        return {}
    return {row["id"]: row.get("key_fact_found") for row in json.loads(path.read_text("utf-8"))}


def judge_all(judge: Judge, labels: list[dict]) -> list[dict]:
    results = []
    for entry in labels:
        print(f"judging {entry['id']}...", flush=True)
        try:
            judgement = judge.judge(
                question=entry["question"],
                expected=entry["expected"],
                answer=entry["answer"],
            )
            results.append(
                {
                    "id": entry["id"],
                    "kind": entry["kind"],
                    "human": entry["verdict"],
                    "judge": judgement.verdict,
                    "reasoning": judgement.reasoning,
                    "error": None,
                }
            )
        except JudgingError as exc:
            results.append(
                {
                    "id": entry["id"],
                    "kind": entry["kind"],
                    "human": entry["verdict"],
                    "judge": None,
                    "reasoning": "",
                    "error": str(exc),
                }
            )
    return results


def print_report(results: list[dict], substring: dict[str, bool | None]) -> None:
    def shown(found: bool | None) -> str:
        return "-" if found is None else ("yes" if found else "NO")

    print(f"\n{'id':<5}{'kind':<18}{'substring':>10}{'judge':>11}{'human':>11}   agree")
    for r in results:
        agree = "-" if r["judge"] is None else ("yes" if r["judge"] == r["human"] else "NO")
        judged = r["judge"] or "FAILED"
        print(
            f"{r['id']:<5}{r['kind']:<18}{shown(substring.get(r['id'])):>10}"
            f"{judged:>11}{r['human']:>11}   {agree}"
        )

    graded = [r for r in results if r["judge"] is not None]
    agreed = [r for r in graded if r["judge"] == r["human"]]
    print(f"\nJudged {len(graded)} of {len(results)} answers, prompt {PROMPT_VERSION}.")
    if not graded:
        return
    print(
        f"  Agreed with the hand labels: {len(agreed)}/{len(graded)}"
        f"  ({len(agreed) / len(graded):.0%})"
    )

    # The headline is close to meaningless on its own: the labels are lopsided, so a judge
    # that says "correct" to everything scores well. What matters is the handful marked
    # incorrect by hand.
    negatives = [r for r in graded if r["human"] == "incorrect"]
    if negatives:
        caught = [r["id"] for r in negatives if r["judge"] == "incorrect"]
        missed = [r["id"] for r in negatives if r["judge"] != "incorrect"]
        print(f"\n  Of the {len(negatives)} answer(s) labelled incorrect by hand:")
        print(f"    caught: {', '.join(caught) or 'none'}")
        print(f"    missed: {', '.join(missed) or 'none'}")
        print(
            f'  A judge that answered "correct" every time would still agree'
            f" {len(graded) - len(negatives)}/{len(graded)} times, so the line above"
            " matters more than the percentage."
        )

    disagreements = [r for r in graded if r["judge"] != r["human"]]
    if disagreements:
        print("\n  Disagreements — read each one and decide who was right:")
        for r in disagreements:
            print(f"\n    {r['id']}  human said {r['human']}, judge said {r['judge']}")
            print(f"      {r['reasoning']}")

    failed = [r["id"] for r in results if r["judge"] is None]
    if failed:
        print(f"\n  Could not be judged: {', '.join(failed)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the judge over the hand-labelled answers.")
    parser.add_argument("--labels", type=Path, default=LABELS_PATH)
    args = parser.parse_args()

    data = load_labels(args.labels)
    labels = [entry for entry in data["labels"] if entry["verdict"].strip()]
    if not labels:
        print("No verdicts filled in yet.")
        return

    results = judge_all(Judge(build_provider()), labels)
    print_report(results, substring_verdicts(data.get("judged_run", "")))

    RUNS_DIR.mkdir(exist_ok=True)
    out = RUNS_DIR / f"judge_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(
        json.dumps(
            {
                "prompt_version": PROMPT_VERSION,
                "judged_run": data.get("judged_run"),
                "results": results,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved details to {out}")


if __name__ == "__main__":
    main()

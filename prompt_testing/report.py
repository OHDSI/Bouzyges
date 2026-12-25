"""\
Print tables for a results file of `prompt_testing.run`.

    python -m prompt_testing.report prompt_testing/results/first.jsonl
"""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from prompt_testing.run import HERE, load_questions, read_results


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval of a proportion."""
    p = successes / n
    denominator = 1 + z**2 / n
    centre = p + z**2 / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return (centre - spread) / denominator, (centre + spread) / denominator


def majority_error(wrong: int, parseable: int) -> float | None:
    """Chance that 2 of 3 votes are wrong, p^2 (3 - 2p)."""
    if not parseable:
        return None
    p = wrong / parseable
    return p**2 * (3 - 2 * p)


def summarise(records: list[dict], questions: list[dict]) -> tuple[dict, int]:
    """\
Answer counts per (config hash, variant, variant hash) and question, and the
number of lines left out because their question changed or is gone.
"""
    by_id = {q["id"]: q for q in questions}
    groups: dict[tuple, dict[str, Counter]] = {}
    stale = 0
    for record in records:
        if record["type"] != "ask":
            continue
        question = by_id.get(record["question_id"])
        if question is None or any(
            record[field] != question[field] for field in ("term", "concept")
        ):
            stale += 1
            continue
        key = tuple(
            record[f] for f in ("config_hash", "variant", "variant_hash")
        )
        counts = groups.setdefault(key, {}).setdefault(
            question["id"], Counter()
        )
        counts[record["answer"]] += 1
    return groups, stale


def class_rate(
    answers: dict[str, Counter], expected: dict[str, str], truth: str
) -> str:
    """Share of wrong answers among all asks of questions expecting `truth`."""
    wrong_answer = "NAY" if truth == "AYE" else "AYE"
    wrong = total = 0
    for qid, counts in answers.items():
        if expected[qid] == truth:
            wrong += counts[wrong_answer]
            total += counts.total()
    return f"{wrong / total:.0%} ({wrong}/{total})" if total else "n/a"


def render(records: list[dict], questions: list[dict]) -> str:
    groups, stale = summarise(records, questions)
    expected = {q["id"]: q["expected"] for q in questions}
    configs = {r["config_hash"]: r for r in records if r["type"] == "ask"}

    lines = []
    if stale:
        lines.append(
            f"Left out {stale} lines: question changed or not in the file."
        )

    for config_hash in dict.fromkeys(key[0] for key in groups):
        config = configs[config_hash]
        lines.append(
            f"\n=== config {config_hash}: {config['model']} at "
            f"{config['endpoint']} {json.dumps(config['options'])}"
        )
        here = {k[1:]: v for k, v in groups.items() if k[0] == config_hash}
        names = Counter(name for name, _ in here)
        labels = {
            key: key[0] if names[key[0]] == 1 else f"{key[0]}#{key[1]}"
            for key in here
        }
        baselines = {k: v for k, v in here.items() if k[0] == "baseline"}

        for key, answers in here.items():
            lines.append(f"\n--- {labels[key]}")
            lines.append(
                f"{'question':<32} {'exp':<3} {'correct':>7}  {'95% CI':<11}"
                f" {'unparsed':>8} {'2of3 err':>8}"
            )
            errors: dict[str, list[float]] = {"AYE": [], "NAY": []}
            unparsed = asks = 0
            for qid, counts in sorted(answers.items()):
                truth = expected[qid]
                n = counts.total()
                correct = counts[truth]
                low, high = wilson(correct, n)
                error = majority_error(
                    n - counts[None] - correct, n - counts[None]
                )
                if error is not None:
                    errors[truth].append(error)
                unparsed += counts[None]
                asks += n
                score = f"{correct}/{n}"
                shown = "n/a" if error is None else f"{error:.0%}"
                lines.append(
                    f"{qid:<32} {truth:<3} {score:>7}  "
                    f"{low:.2f}-{high:.2f}   {counts[None]:>8} {shown:>8}"
                )

            lines.append(
                f"False AYE rate (NAY questions): "
                f"{class_rate(answers, expected, 'NAY')}"
            )
            lines.append(
                f"False NAY rate (AYE questions): "
                f"{class_rate(answers, expected, 'AYE')}"
            )
            lines.append(
                f"Unparseable rate: {unparsed / asks:.0%} ({unparsed}/{asks})"
            )
            for truth, values in errors.items():
                if values:
                    lines.append(
                        f"Mean production error, {truth} questions: "
                        f"{sum(values) / len(values):.0%}"
                    )

            if key[0] == "baseline":
                continue
            for base_key, base in baselines.items():
                lines.append(f"Versus {labels[base_key]}, share correct:")
                worse = []
                for qid in sorted(answers.keys() & base.keys()):
                    difference = (
                        answers[qid][expected[qid]] / answers[qid].total()
                        - base[qid][expected[qid]] / base[qid].total()
                    )
                    lines.append(f"  {qid:<30} {difference:+.0%}")
                    if difference < 0:
                        worse.append(qid)
                lines.append(f"  Worse: {', '.join(worse) or 'none'}")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", type=Path)
    parser.add_argument(
        "--questions", type=Path, default=HERE / "questions.json"
    )
    args = parser.parse_args()
    records, _ = read_results(args.results)
    print(render(records, load_questions(args.questions)))


if __name__ == "__main__":
    main()

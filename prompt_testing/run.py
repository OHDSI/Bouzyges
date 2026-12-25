"""\
Ask every question `--reps` times with every prompt variant.

    python -m prompt_testing.run --out prompt_testing/results/first.jsonl

One JSON line is appended per completed ask, so a stopped run resumes where it
left off when started again with the same output file.
"""

import argparse
import asyncio
import datetime
import hashlib
import json
import subprocess
import time
from pathlib import Path

import httpx2

from parameters import PARAMS
from prompt import OpenAIPromptFormat, Prompt
from prompt_testing.variants import VARIANTS
from prompter import OpenAIPrompter, Prompter
from utils.env import load_dotenv
from utils.exceptions import PrompterError
from utils.types import SCTDescription

HERE = Path(__file__).parent


def digest(value: object) -> str:
    text = json.dumps(value, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def load_questions(path: Path, split: str = "all") -> list[dict]:
    questions = json.loads(path.read_text())
    if isinstance(questions, dict):
        questions = questions["questions"]
    ids = [q["id"] for q in questions]
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate question ids in {path}")
    for q in questions:
        if q["type"] != "subsumption" or q["expected"] not in ("AYE", "NAY"):
            raise ValueError(f"Unsupported question: {q['id']}")
    return [q for q in questions if split == "all" or q["split"] == split]


def read_results(path: Path) -> tuple[list[dict], int]:
    """\
Parsed lines of a results file, and the length in bytes of the intact part: a
half-written last line is not included.
"""
    records: list[dict] = []
    intact = 0
    if path.exists():
        for line in path.read_bytes().splitlines(keepends=True):
            if not line.endswith(b"\n"):
                break
            records.append(json.loads(line))
            intact += len(line)
    return records, intact


def ask_key(record: dict) -> tuple:
    return tuple(
        record[field]
        for field in (
            "variant",
            "prompt_hash",
            "config_hash",
            "question_id",
            "rep",
        )
    )


async def fetch_props(
    http_client: httpx2.AsyncClient, endpoint: str
) -> dict | None:
    """Server-side defaults of a llama.cpp server, None for other servers."""
    url = endpoint.rstrip("/").removesuffix("/v1") + "/props"
    try:
        response = await http_client.get(url, timeout=10)
        response.raise_for_status()
        return response.json()
    except httpx2.HTTPError, ValueError:
        return None


def props_fingerprint(props: dict | None) -> dict | None:
    """The parts of `/props` that change answers."""
    if props is None:
        return None
    return {
        "model_path": props.get("model_path"),
        "params": props.get("default_generation_settings", {}).get("params"),
    }


def git_commit() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=HERE,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() or None


def now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat()


def form_prompt(variant: str, question: dict) -> Prompt:
    return VARIANTS[variant].form_subsumption(
        question["term"], SCTDescription(question["concept"])
    )


def variant_hash(fmt: OpenAIPromptFormat) -> str:
    """Identifies the wording of a variant, independently of the question."""
    prompt = fmt.form_subsumption("{term}", SCTDescription("{concept}"))
    return digest(prompt.to_json()["prompt_text"])


def plan_asks(
    config: dict, variants: list[str], questions: list[dict], reps: int
) -> list[tuple[Prompt, dict]]:
    """\
All asks in round-robin order, each as the prompt to send and the fields of its
result line that are known beforehand.
"""
    asks = []
    for rep in range(1, reps + 1):
        for question in questions:
            for variant in variants:
                prompt = form_prompt(variant, question)
                options = {**(prompt.api_options or {}), **config["options"]}
                record = {
                    "type": "ask",
                    "variant": variant,
                    "variant_hash": variant_hash(VARIANTS[variant]),
                    "prompt_hash": digest(prompt.to_json()["prompt_text"]),
                    "config_hash": digest(
                        [config["endpoint"], config["model"], options]
                    ),
                    "model": config["model"],
                    "endpoint": config["endpoint"],
                    "options": options,
                    "question_id": question["id"],
                    "term": question["term"],
                    "concept": question["concept"],
                    "rep": rep,
                }
                asks.append((prompt, record))
    return asks


async def ask(prompter: OpenAIPrompter, prompt: Prompt, record: dict) -> dict:
    start = time.monotonic()
    completion = await prompter._get_completion(
        messages=prompt.prompt_message, **record["options"]
    )
    duration = time.monotonic() - start

    choice = completion.choices[0]
    response = choice.message.content or ""
    answer = None
    if choice.finish_reason != "length":
        try:
            answer = "AYE" if Prompter.unwrap_bool_answer(response) else "NAY"
        except PrompterError:
            pass

    usage = completion.usage
    return {
        **record,
        "response": response,
        "reasoning": getattr(choice.message, "reasoning_content", None),
        "answer": answer,
        "finish_reason": choice.finish_reason,
        "prompt_tokens": usage.prompt_tokens if usage else None,
        "completion_tokens": usage.completion_tokens if usage else None,
        "duration": round(duration, 2),
        "timestamp": now(),
    }


async def run(
    config: dict,
    variants: list[str],
    questions: list[dict],
    reps: int,
    out: Path,
    concurrency: int = 1,
) -> int:
    """Issue the asks missing from `out`, and return how many there were."""
    records, intact = read_results(out)
    done = {ask_key(r) for r in records if r["type"] == "ask"}
    asks = plan_asks(config, variants, questions, reps)
    missing = [(p, r) for p, r in asks if ask_key(r) not in done]

    async with httpx2.AsyncClient() as http_client:
        prompter = OpenAIPrompter(
            prompt_format=OpenAIPromptFormat(),
            api_parameters=PARAMS.api.model_copy(
                update={
                    "cache_db": None,
                    "openai_endpoint": config["endpoint"],
                    "request_timeout": config.get("request_timeout", 0),
                }
            ),
            http_client=http_client,
            model=config["model"],
        )

        props = await fetch_props(http_client, config["endpoint"])
        for record in records:
            if record["type"] == "run" and props_fingerprint(
                record["props"]
            ) != props_fingerprint(props):
                raise SystemExit(
                    f"/props of the server differ from those recorded in {out}"
                    ": use a new output file"
                )

        print(f"{len(asks)} asks planned, {len(missing)} missing")
        if not missing:
            return 0

        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("a", encoding="utf-8") as file:
            file.truncate(intact)

            def write(record: dict) -> None:
                file.write(json.dumps(record) + "\n")
                file.flush()

            write(
                {
                    "type": "run",
                    "config": config,
                    "props": props,
                    "git_commit": git_commit(),
                    "timestamp": now(),
                }
            )

            queue = iter(enumerate(missing, 1))

            async def worker() -> None:
                for number, (prompt, record) in queue:
                    result = await ask(prompter, prompt, record)
                    write(result)
                    print(
                        f"[{number}/{len(missing)}] {result['variant']} "
                        f"{result['question_id']} rep {result['rep']}: "
                        f"{result['answer']} ({result['duration']} s)",
                        flush=True,
                    )

            async with asyncio.TaskGroup() as group:
                for _ in range(concurrency):
                    group.create_task(worker())

    return len(missing)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument(
        "--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS)
    )
    parser.add_argument(
        "--questions", type=Path, default=HERE / "questions.json"
    )
    parser.add_argument(
        "--split", choices=("dev", "holdout", "all"), default="dev"
    )
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    load_dotenv()
    asyncio.run(
        run(
            json.loads(args.config.read_text()),
            args.variants,
            load_questions(args.questions, args.split),
            args.reps,
            args.out,
            args.concurrency,
        )
    )


if __name__ == "__main__":
    main()

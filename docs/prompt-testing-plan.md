# Prompt cross-testing: plan

A small harness that asks each question 20 times with each prompt variant and reports which variant answers correctly most often. Scope of the first version is subsumption (`[AYE]`/`[NAY]`) questions. Time is not a constraint: a full live run may take a day. The priority is that the framework is correct before any long run starts.

## Motivating case

For 'Minor laceration of thoracic trachea', the subsumption query against 105728003 'Nursing observation AND/OR diagnosis' (run log `bouzyges-20261223-113041.log`, line 2973) got `[AYE]`. The model invented a scope from the concept name. The concept is primitive, Hermes has no text definition or extra synonym for it, so the LLM is the only check. One trial call of the current prompt to qwen3.5-4b also answered `[AYE]`, so the weak model can reproduce the error.

## Design

Reuse the production code for everything that affects the answer, and write new code only for looping, recording and reporting.

| Part | Source |
|---|---|
| Prompt construction | `OpenAIPromptFormat` and subclasses |
| Request, endpoint, transient-error retry | `OpenAIPrompter._get_completion`, with `cache_db=None`; endpoint and model from the run config |
| Answer parsing | `Prompter.unwrap_bool_answer` |
| Loop, JSONL output, report | new |

The harness does not call `prompt_subsumption`. That method goes through `ask_many` (majority vote, stops early), the SQLite cache and up to 3 parse retries, all of which hide the raw distribution. The cache keys on (attempt, model, prompt, api options), so repeated asks would be served from it after the first run.

New files, standard library plus existing dependencies:

```
prompt_testing/
  variants.py       name -> PromptFormat instance
  questions.json    committed fixture
  build_dataset.py  one-off, queries Hermes on localhost:8090
  config.json       endpoint, model, request options (one file per setup)
  run.py            --config --variants --questions --reps 20 --out results/x.jsonl
  report.py         reads JSONL, prints tables
  results/          add to .gitignore
```

`OPENAI_API_KEY` must be set to any non-empty value, or the prompter refuses to start.

## Variants

The list below is the plan for the run of 2026-12-23. The current variants are `baseline` (production), `legacy` (the production prompt of that run, frozen), and `no-invented-scope`, `whole-name`, `own-meaning` and `combined`, which add rules to the current question. `necessity` and `clean-system` are now part of production and were removed. A variant is a subclass of `OpenAIPromptFormat` that overrides `form_subsumption` or `_form_shared_history`. The winner reaches production by moving that method body into `OpenAIPromptFormat`. One small production change is needed: rename `__finalise_prompt` to `_finalise_prompt`, because name mangling hides it from subclasses.

Starting set, one change each so effects can be told apart:

1. `baseline`: current code, unchanged.
2. `necessity`: "Is every case of '{term}' necessarily a case of '{concept}', from the meaning of the term alone? If it is only possible or usually true, answer NAY."
3. `no-invented-scope`: adds "Do not guess what a concept covers beyond what its name states".
4. `clean-system`: a short system message for yes/no questions. The current one says "This is the second time you are being asked the question", carries an unrelated multiple-choice example and lacks a space in "theterm".
5. `children` (optional, last): lists the concept's children as context. SNOMED is open world, so this list is not a definitive scope and may raise false NAY. It needs a worker change to ship, because `check` passes no `supertype_context` today.

Combine the best single changes into one more variant after the first round.

## Questions and dataset

One JSON object per question:

```
{"id", "type": "subsumption", "term", "concept_id", "concept",
 "expected": "AYE"|"NAY", "source", "rationale", "split": "dev"|"holdout"}
```

An agent drafts the pairs with a rationale each, and the user approves them before any run. About 24 questions, half true and half false, so that a variant cannot win by always answering NAY. One third is `holdout`, run only for the final comparison, to catch wording tuned to the dev questions.

Question terms are seeded from a random sample of `Test.csv` rows (seed 20261223), plus the nursing case from the log. ICD-11 "(TM2)" terms are excluded altogether, from the sample and from the question set. Sampled terms have no SNOMED ancestors of their own, so their expected answers come from review; the Hermes-derived true pairs below supplement them.

- **False (from the run).** The six subsumption queries in the log: the nursing case, 'Finding of general physiological development', 'Finding related to cerebrospinal fluid', 'WHO performance status finding', 'Able to tolerate changing diaper' and 'Social context finding' (the last has no recorded answer). Each gets an expected answer by review, not by copying the model.
- **True.** Pick concepts near the motivating case (injuries, respiratory findings) and some unrelated findings. Use the preferred term as `term`. Take inferred ancestors from Hermes (`expand?ecl=>id`) and keep only primitive ones (`definitionStatusId` 900000000000074008), since production asks the LLM about primitive concepts only. Skip trivial tops.
- **False (hard).** Concepts near the true ancestors, such as their siblings. "Not a SNOMED ancestor" does not prove a pair false, so the user checks every false pair with particular care.

The fixture holds all text it needs, plus the SNOMED release (20261201). Nothing reads the scratchpad `graph.json` or Hermes at test time.

## Running

- **Run config:** model, endpoint and request options. `run.py` merges the options over `prompt.api_options` and passes the result to `_get_completion`, which already forwards keyword arguments to `chat.completions.create`. No prompter change is needed. Standard options (`temperature`, `reasoning_effort`, `max_tokens`) go at top level. Server-specific ones (`top_k`, `chat_template_kwargs`) go under `extra_body`, because the client rejects unknown arguments. Temperature and reasoning behave very differently between models, so later tuning is a new config file, not new code.
- **First run:** production settings, so `presence_penalty=-0.25` from the prompt and no other sampling option. The llama.cpp server then supplies temperature 0.8, top_k 40, top_p 0.95, min_p 0.05 and a random seed. No `seed` is sent.
- **Length:** the first config adds `max_tokens=2048` as a guard against loops; production sets none. A `length` finish counts as unparseable.
- **Order:** round-robin, all (variant, question) pairs at rep 1, then rep 2, up to 20. A stopped run is still balanced and readable.
- **Concurrency:** 1. The server has one slot, so parallel requests only queue. Make it a `--concurrency` option for other endpoints.
- **Resume:** append one JSONL line per completed ask, flushed. On restart skip existing (variant, prompt hash, config hash, question id, rep) keys. The config hash covers endpoint, model and merged request options, so editing a prompt or a setting runs it again and settings are never pooled. Server-side defaults are not in the request, so `run.py` refuses to append to a file whose recorded `/props` (model file, sampling values) differ from the server's. A half-written last line is dropped.
- **Errors:** API failures are retried by the existing decorator and are not recorded as answers.

Runtime, from one live call (434 prompt and 351 completion tokens, 43 s, about 9 tokens/s): take 40 s per ask. One variant over 24 questions at 20 reps is 480 asks, about 5 h. Four variants are about 21 h, which fits the one-day budget. Other settings, reasoning above all, can change this a lot.

## Output and metrics

Each JSONL line: variant, prompt hash, config hash, model, endpoint, merged request options, question id, rep, raw response (and reasoning text if the server returns it separately), parsed answer (`AYE`, `NAY` or null), finish reason, token counts, duration, timestamp. The first line of a run records the config, `/props` where the server has it, and git commit. `report.py` never pools different config hashes.

Report per variant and config:

- **Per question:** correct out of 20, with a Wilson 95% interval.
- **False AYE rate** (on NAY questions) and **false NAY rate** (on AYE questions), reported separately and never merged into one accuracy figure.
- **Unparseable rate.** `unwrap_bool_answer` rejects a response that names both `[AYE]` and `[NAY]`, or neither, unless its last line names exactly one. Count these as their own outcome, because in production they cost retries and can abort the term.
- **Production error estimate:** chance that 2 of 3 votes are wrong, p²(3−2p), where p is the wrong share of parseable answers.
- **Versus baseline:** per-question difference, and the questions that got worse.

Uncertainty at n=20 is large: 10/20 means roughly 0.30 to 0.70, and 20/20 only shows at least 0.84. Treat differences under about 30 points on a single question as noise. Averages over questions are steadier, but 12 questions per class is still a small sample of clinical language.

## Verifying the harness

Unit tests in `tests/test_prompt_testing.py`, with a fake completion function:

- `baseline` produces a `Prompt` equal to `OpenAIPromptFormat().form_subsumption(...)`.
- 20 reps make 20 requests and never touch a cache.
- A response naming both options is recorded as unparseable.
- A restarted run issues only the missing asks, and a changed request option makes all asks missing again.
- Request options, including `extra_body`, reach the completion call and the JSONL line.
- Report numbers match a hand-computed small JSONL.

Then one live smoke run: 2 questions, 1 rep, both variants `baseline` and `necessity`.

## Later question types

The loop, output and resume logic stay. Each type adds a `form_*` call, a parser and a way to score.

- **Attribute presence:** also boolean. True cases come from a concept's inferred attributes. Absence in SNOMED does not prove falsity, so false cases need review, as above.
- **Attribute value:** multiple choice, scored with `unwrap_class_answer`. A question stores its options and the accepted answers, which may include the escape word. Report wrong choice, false escape and missed escape separately.

The log holds 20 presence and 30 value queries to seed these.

## Phases

1. `run.py`, `report.py`, run config, `baseline`, tests with the fake completion, then the smoke run.
2. `questions.json`: an agent drafts, the user approves.
3. Other variants; run dev questions to 20 reps.
4. Winner and baseline on holdout.
5. Review: the user and the main agent go over the winners together. Two new subagents with fresh context each give independent feedback on the baseline prompt against the new one.
6. Move the winner into `OpenAIPromptFormat`.
7. Attribute presence, then values.

## Decisions

- **Time:** a full live run may take a day. Get the framework right first.
- **Questions:** an agent drafts pairs with rationales; the user approves.
- **Winner:** false AYE is the worst kind of error in Bouzyges. Pick the variant with the fewest false AYE among those whose false NAY rate is at most 10 points above baseline.
- **Final check:** joint review of the winners, plus feedback from two fresh subagents on old against new. No separate production-model run.
- **Settings:** model, endpoint, sampling and reasoning are run configuration. The first run uses production settings.

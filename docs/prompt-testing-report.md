# Prompt cross-testing: report

Run of 2026-12-23, stopped early at the user's request. Design and metrics are in `prompt-testing-plan.md`.

## Verdict

**No winner.** The four variants differ by one or two wrong answers each, which is noise at this size. **No tested wording fixes the motivating case:** 'Minor laceration of thoracic trachea' under 'Nursing observation AND/OR diagnosis' was answered `[AYE]` (wrong) in 10 of 12 asks, and every variant got it wrong at least 2 times out of 3. Keep the production prompt as it is for now.

Since this run the production prompts and the yes/no parser were rewritten. `baseline` below means the prompt at the time, now the `legacy` variant.

## What was run

- Model `qwen3.5-4b` (Q4_K_M) on a local server, `presence_penalty=-0.25`, `max_tokens=2048`, other sampling at server defaults (temperature 0.8).
- 19 dev questions (9 expect AYE, 10 expect NAY) and 4 variants. The 9 holdout questions were not run.
- 225 of 380 planned asks (5 reps; the plan's 20 was not the target of this run). Reps 1 and 2 are complete. Rep 3 lacks 3 asks: `necessity`, `no-invented-scope` and `clean-system` on `nay-nerve-sensory`.
- The run was restarted once after 70 asks and resumed, with the same commit (`a2c7fcf`) and config hash (`0f309b617c99`). The working tree had uncommitted changes.

Variants: `baseline` is the production prompt. `necessity` asks whether every case of the term is necessarily a case of the concept. `no-invented-scope` adds "Do not guess what a concept covers beyond what its name states." `clean-system` replaces the system message with a short yes/no one.

## Results per variant

| Variant | False AYE | False NAY | Unparseable | False AYE without the nursing case |
|---|---|---|---|---|
| `baseline` | 4 of 30 (13%) | 0 of 27 | 4 of 57 (7%) | 1 of 27 |
| `necessity` | 2 of 29 (7%) | 1 of 27 (4%) | 2 of 56 (4%) | 0 of 26 |
| `no-invented-scope` | 2 of 29 (7%) | 1 of 27 (4%) | 1 of 56 (2%) | 0 of 26 |
| `clean-system` | 4 of 29 (14%) | 1 of 27 (4%) | 0 of 56 | 1 of 26 |

In the False AYE and False NAY columns, n is all asks of the questions expecting NAY or AYE, **including unparseable ones** (this is how `report.py` counts). An unparseable answer is not counted as wrong, so it makes a rate look lower. `baseline` had 3 unparseable answers on NAY questions, so its false AYE rate among parsed answers is 4 of 27 (15%). In the last column of counts, n is 3 fewer asks. In the Unparseable column, n is all asks of the variant.

## Questions with any error

Cells are correct answers out of asks. "u" marks an unparseable answer; the rest of the shortfall is wrong answers.

| Question | Term / concept | Expected | baseline | necessity | no-invented-scope | clean-system |
|---|---|---|---|---|---|---|
| `nay-trachea-nursing` | Minor laceration of thoracic trachea / Nursing observation AND/OR diagnosis | NAY | 0/3 | 1/3 | 1/3 | 0/3 |
| `nay-nerve-sensory` | Nerve root and plexus compressions / Sensory nervous system finding | NAY | 2/3 (1u) | 2/2 | 2/2 | 1/2 |
| `nay-chromosome-hereditary` | Deletions of the short arm of chromosome 11 / Hereditary disease | NAY | 2/3 | 3/3 | 3/3 | 3/3 |
| `nay-lichen-pigmented` | Lichen sclerosus of other specified sites / Pigmented skin lesion | NAY | 2/3 (1u) | 2/3 (1u) | 3/3 | 3/3 |
| `nay-delivery-antenatal` | Care or examination immediately after delivery / Routine antenatal care | NAY | 2/3 (1u) | 3/3 | 3/3 | 3/3 |
| `aye-trachea-injury` | Minor laceration of thoracic trachea / Traumatic or non-traumatic injury | AYE | 3/3 | 2/3 | 3/3 | 3/3 |
| `aye-nerve-neuro` | Nerve root and plexus compressions / Neurological finding | AYE | 2/3 (1u) | 3/3 | 3/3 | 2/3 |
| `aye-frostbite-injury` | Frostbite of finger / Traumatic or non-traumatic injury | AYE | 3/3 | 3/3 | 2/3 | 3/3 |
| `aye-pancreas-injury` | Contusion of pancreas / Traumatic or non-traumatic injury | AYE | 3/3 | 2/3 (1u) | 3/3 | 3/3 |
| `aye-delivery-reproductive` | Care or examination immediately after delivery / Reproductive care | AYE | 3/3 | 3/3 | 2/3 (1u) | 3/3 |

The other 9 dev questions were answered correctly in every ask: bone tumour, gout (purine and pyrimidine), paresthesia, phenylketonuria, hypoglycaemia, and the trachea case against CSF, general physiological development and diaper changing.

### The nursing case

The wrong answers read 'AND/OR diagnosis' as covering any diagnosis, including a medical one: a tracheal laceration is a diagnosis, so it falls under the concept. The two correct answers separated a medical diagnosis from a nursing observation or nursing diagnosis. So the model can make the distinction but usually does not. Taking the 10 of 12 wrong share, a 2-of-3 vote would be wrong about 93% of the time, so voting does not help.

## Unparseable answers

There were 7.

- **5 finished normally and ended with a correct final line**, but named both `[AYE]` and `[NAY]` somewhere, which `unwrap_bool_answer` rejects. Some restated both options while reasoning; others opened with `[AYE]` and concluded `[NAY]`. Questions: `aye-pancreas-injury`, `aye-delivery-reproductive`, `nay-delivery-antenatal`, `nay-lichen-pigmented` (`necessity`), `aye-nerve-neuro`.
- **2 hit the 2048-token limit** (`finish_reason: length`), both `baseline`: `nay-lichen-pigmented` and `nay-nerve-sensory`. Both were still second-guessing themselves when cut off, although both had already leaned NAY. Production sets no `max_tokens`, so there they would run longer.

The first kind is a parser limit rather than a model error. In production it costs retries.

## Timing

3.2 hours of request time, 14:49 to 18:02 UTC. Median 41 s per ask, mean 51 s, range 15 to 321 s.

| Variant | Median s | Median completion tokens |
|---|---|---|
| `baseline` | 47 | 332 |
| `necessity` | 55 | 364 |
| `no-invented-scope` | 45 | 295 |
| `clean-system` | 26 | 167 |

`clean-system` is clearly faster: its prompt is about 170 tokens against about 430, and its answers are about half as long. This is the one difference large enough to trust. It did not come with better accuracy.

## Limits

- One small model. Nothing here says how a larger model behaves.
- About 3 reps. A 3/3 only shows a true rate of at least 0.44.
- Expected answers were drafted by an agent and only partly reviewed by the user.
- 10 of the 12 false AYE come from one question, so the evidence on false AYE is thin. Most questions are too easy to separate the variants.
- No holdout run.

## Background

- The case was found in the run log `bouzyges-20261223-113041.log`.
- The graph of that run showed that the queried supertype candidates are real direct children of 'Clinical finding' (372 of them, confirmed in Hermes), so no traversal bug was seen.
- A primitive concept with no attributes always passes the inferred-subsumption gate (`check_inferred_subsumption` in `snomed/base.py`), so the LLM is the only check.
- Hermes offers no definition or extra synonym for 105728003, so the model has only the name to go on.
- The production system prompt has known flaws: it says "This is the second time you are being asked the question", carries an unrelated multiple-choice example and lacks a space in "theterm". `clean-system` removes these but did not reduce errors here.

## How to resume

Start the same model server with the same sampling defaults (`run.py` refuses to append otherwise), then:

```
uv run --frozen python -m prompt_testing.run --reps 5 --out prompt_testing/results/first.jsonl
uv run --frozen python -m prompt_testing.report prompt_testing/results/first.jsonl
```

This no longer resumes the run above: `baseline` is now a new prompt, two of the variants are gone, and answers are not shared between `baseline` and `legacy`. The command would ask all current variants. Use a new output file for new runs. The results file is gitignored.

## Next steps (proposals, not decided)

1. Add harder questions of the same kind as the nursing case: broad catch-all groupers such as "X AND/OR Y" concepts, where the name invites a loose reading. More reps on the current easy questions would add little.
2. Decide whether this needs a gate or structural handling instead of wording: for example, a skip or review list for such groupers, or a stricter rule for primitive concepts with no attributes.
3. Test a larger model on the nursing case alone, to see whether the error is specific to this one.
4. Consider letting the parser use the final "The answer is" line, which would have recovered 5 of the 7 unparseable answers. This changes production code.
5. Consider fixing the system prompt flaws on their own merits.

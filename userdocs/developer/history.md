# Run history format

Every run records `history.jsonl` in its directory, one [JSON object to a line](https://jsonlines.org/), appended as it happens, so that it holds up to the moment a run stops or breaks. Each line has an `event` and a `time`, and all but `run` a `job`, which identifies an input row by a hash of its `vocab`, `code`, `term` and context:

- `run`, the first line and one more for every [resume](../guide/resume.md): what is needed to judge whether the history is stale, namely the SNOMED CT release, model, `s1` (the System One endpoint and model, if used), prompts, application version and configuration (secrets are never part of it), the absolute path of the input file, and `format`, the schema version of the history;
- `job`: an input row and its identifier;
- `decision`: an answer of the LLM (`by` is `llm`), of a [System One](../guide/system-one.md) model (`s1`) or of a rule (`rule`, with its `reason`: `attribute_match`, `attribute_mismatch`, `descendant_of_rejected`, `no_values`, `out_of_range`, `redundant_ancestor` or `only_entry_domain`). `question` is `supertype`, `attribute` or `value`, with `accepted`, the `attribute` or `concept` in question, its `parents`, and the `options` there were, all of them even if the LLM was offered fewer. `s1` holds what System One said, if it was asked, whoever decided: `noul`, the probability of "yes", or the `probabilities` of the options and `fits`, the probability that any of them does. An answer that a resumed run took from the history is marked `replayed`;
- `candidates`: the children of the current ancestors that are about to be judged, each with its `parents`;
- `asking`: a question that has gone to a model and is not answered yet, with its `question` and the `concept` or `attribute` it is about;
- `done`, `failed` or `stopped`: how a term ended, with its result (the proximal ancestors as `anchors`, and the `attributes`), the error, or the `reason` (`cancelled` or `aborted`). The SCG expression is not recorded, as it follows from the result: exports and the window make it from there. A rejected term is `failed` with the error `rejected`, and nothing else but its `job` is kept;
- `usage`: one request to a model (`by` is `llm` or `s1`) with its `question`, `model`, `input_tokens` and `output_tokens`, or an answer from the cache (`cached`);
- `llm_response` and `llm_vote`, only with `history.llm_detail: true`: the messages of a question with each raw answer to them and whether it came from the cache, then the answer that won and the votes.

`history.rules: false` leaves out the decisions of rules.

## Attempts and outcomes

Every run or resume that works on a term makes one attempt at it, which starts with a `job` line. The last attempt that ended `done` or `failed` gives the term its outcome. A later attempt that is stopped, cut short by a crash or still running does not take the outcome away:

- a failed or rejected term whose retry is stopped stays failed with the same error, in the window, in exports and on resume. While the retry is running, the window shows how it is going;
- a term that never had an outcome is just stopped;
- the graphs show the latest attempt;
- statistics count the decisions of every term, whether done, failed or pending, taken from one attempt: the one that gave the outcome, or the latest if none has. Requests and tokens are counted over all attempts;
- a resumed run does not ask again what a model has answered in any attempt.

The [output file](../guide/input-output.md#when-the-output-is-written) is made from the history alone, as an export is.

In the code, only the `bouzyges.history` package knows the lines. A run records through `History`, which has a method for each kind of event, and everything else reads the terms from `RunHistory`.

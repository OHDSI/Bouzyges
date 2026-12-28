# Run history format

Every run records `history.jsonl` in its directory, one JSON object to a line, appended as it happens, so that it holds up to the moment a run stops or breaks. Each line has an `event` and a `time`, and all but `run` a `job`, which identifies an input row by a hash of its `vocab`, `code`, `term` and context:

- `run`, the first line and one more for every [resume](../guide/resume.md): what is needed to judge whether the history is stale, namely the SNOMED release, model, prompts, application version and configuration (secrets are never part of it), the absolute path of the input file, and `format`, the schema version of the history;
- `job`: an input row and its identifier;
- `decision`: an answer of the LLM (`by` is `llm`) or of a rule (`rule`, with its `reason`: `attribute_match`, `attribute_mismatch`, `descendant_of_rejected`, `no_values`, `out_of_range`, `redundant_ancestor` or `only_entry_domain`). `question` is `supertype`, `attribute` or `value`, with `accepted`, the `attribute` or `concept` in question, its `parents`, and the `options` there were. An answer that a resumed run took from the history is marked `replayed`;
- `candidates`: the children of the current ancestors that are about to be judged, each with its `parents`;
- `asking`: a question that has gone to the LLM and is not answered yet, with its `question` and the `concept` or `attribute` it is about;
- `done`, `failed` or `stopped`: how a term ended, with its result, the error, or the `reason` (`cancelled` or `aborted`);
- `llm_response` and `llm_vote`, only with `history.llm_detail: true`: the messages of a question with each raw answer to them and whether it came from the cache, then the answer that won and the votes.

`history.enabled: false` turns it off, and `history.rules: false` leaves out the decisions of rules.

# When something fails

## The run does not start

Bouzyges checks the SNOMED CT source, the language model and, if used, [System One](system-one.md) before processing any term. The input file is checked first: see [its requirements](input-output.md#input). If a check fails, the message says why. Usual causes are a wrong endpoint, a missing or rejected API key, or a model name the provider does not offer. With Azure, the deployment name can not always be checked. A wrong one then stops the run at the first question.

## Some terms fail

Short outages and throttling are handled by retrying, so you do not need to do anything. A term that still gets no result is listed as failed, and the run goes on with the rest:

- with `JSON` output, in the `failed` list of the output file;
- with `SCG` and `CRS`, in a second file next to the output, with `.failed` in its name;
- with `history_only`, only in the [run history](../developer/history.md), which the [result screen](gui.md#results) shows.

To try the failed terms again, [resume the run](resume.md).

## The run stops early

A run stops at once if retrying can not help: the API key is rejected, your quota runs out, the model or deployment is missing, or the SNOMED CT server answers "not found". It also stops if the SNOMED CT source, the language model or System One stays unavailable.

Fix the cause, then [resume the run](resume.md).

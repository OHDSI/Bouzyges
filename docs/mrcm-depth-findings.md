# MRCM attributes by anchor depth: findings

Source: Hermes (branch `bouzyges-routes`) serving the International release
20261201, route `/v1/snomed/mrcm-domain-attributes`, queried with `curl` only.
Snowstorm was not reachable, so nothing here is verified against it.

## What differs by depth

Attribute sets were compared for the whitelisted tops and for 400 random
concepts under each (Clinical finding: 129,964 concepts; Procedure: 63,049),
with `proximalPrimitiveModeling` off.

| Top | Attributes at top | Deeper concepts | Added at depth |
|---|---|---|---|
| Clinical finding (404684003) | 20 | 273 of 400 (68%) are under Disease (64572001) | 129453003 Has deficiency of, 1395997003 Has excess of (domain 64572001) |
| Procedure (71388002) | 24 | 159 of 400 (40%) are under Evaluation procedure (386053000) | 116686009 Has specimen, 246093002 Component, 370129005 Measurement method, 370130000 Property, 370132008 Scale type, 370134009 Time aspect (domain 386053000) |

Only two attribute-set signatures occur per hierarchy. Attributes only
accumulate with depth; none is removed.

Range rows and cardinalities: for the 400+400 sampled concepts no attribute
present at the top had a different range constraint at depth, and the
domain rows (cardinality, grouping) of the shared attributes at one deep
example per hierarchy were identical to those at the top. Ranges hang off the
attribute, so they do not change. The loop still checks chosen values against
a refreshed range as a guard.

## proximalPrimitiveModeling

Procedure (71388002) returns 24 attributes without the flag and 30 with it.
The Evaluation procedure domain has parent domain Procedure, domain constraint
`<< 386053000` and proximal primitive constraint `<< 71388002`. With the flag
on, Hermes matches a domain by its proximal primitive constraint, so plain
Procedure already matches Evaluation procedure and gets its 6 attributes
(Has specimen and so on) although most procedures are not evaluations. The 30
is exactly the set for concepts under Evaluation procedure. Clinical finding
is unaffected (20 either way), because the Disease domain's proximal primitive
constraint is `<< 64572001` too.

Choice: `proximalPrimitiveModeling=false` is the setting that makes depth
matter correctly: the sub-domain attributes appear only once an anchor is
inside the sub-domain. With the flag on, Procedure never gains attributes by
refinement and every procedure is asked about Has specimen. `snomed/snowstorm.py`
sends `True` ("Maybe?") and was left unchanged, because its interface is out
of scope and Snowstorm's handling of the flag could not be tested here.
Recommendation: set it to false in a separate change after checking Snowstorm.

## How often on the input data (Test.csv)

Test.csv has 45 ICD-11 terms. Each term was mapped to a SNOMED concept by a
crude text search under Clinical finding or Procedure, a proxy for where the
anchors end up (the loop's own anchors need an LLM and were not run). Result:
36 terms landed in the Disease domain (2 extra attributes), 5 in other
findings (no extra), 3 procedure-side hits (1 in Evaluation procedure, 2 not;
the hits are poor proxies), 1 no hit. So roughly 80% of the terms have a
sub-domain attribute set that the single first-anchor query never asked about.
The two Disease attributes (Has deficiency of, Has excess of) will be accepted
for few terms, so the refresh will mostly cost two extra yes/no questions per
term and change the result rarely. The effect is not negligible in
availability, so the work goes ahead; its yield on this input is expected to
be small.

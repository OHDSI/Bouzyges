# Bouzyges workflow

Bouzyges maps a source term to a SNOMED CT concept by alternating between two
sources of truth. The terminology server (Snowstorm or Hermes) knows what is
*possible*: the MRCM domains, the attributes allowed for a domain, the range of
each attribute, the children of a concept, and whether a candidate concept's
definition is compatible with what is already known about the term. The LLM
knows what is *true* of the source term: which domain it belongs to, which
attributes it has, which value fits, and whether a primitive concept is really a
supertype. The terminology server proposes narrow multiple-choice questions, and
the LLM answers them. State accumulates in a `SemanticPortrait`.

Each input term gets its own `BouzygesWorker`. `Bouzyges._run` creates the
workers and runs them concurrently with `asyncio.gather`. Everything below
describes one worker (`BouzygesWorker._run`).

The portrait fields that carry state between steps:

| Field | Meaning |
| --- | --- |
| `ancestor_anchors` | Current set of supertypes (grows by refinement, pruned at the end) |
| `unchecked_attributes` | Attributes the LLM said are present; values not chosen yet |
| `attributes` | Attribute to value, as chosen so far |
| `rejected_attributes` | Attributes with no usable range, or where the LLM picked the escape hatch |
| `asked_attributes` | Attributes the LLM was asked about, present or absent; never asked twice |
| `rejected_supertypes` | Concepts refused by the ontology or the LLM; their descendants are skipped too |
| `relevant_constraints` | MRCM constraints (including value ranges) of the attributes kept |
| `context` | Optional extra text sent with every prompt |

## Main loop

```mermaid
flowchart TD
    IN(["Input terms"]) -->|"one worker per term, asyncio.gather"| W0

    subgraph INIT ["Initialisation (runs once per term)"]
        direction TB
        W0["prompt_supertype: pick the domain of the term"]:::llm
        W1["Add chosen domain to ancestor_anchors"]:::local
        W2["get_attribute_suggestions: MRCM attributes for anchors"]:::onto
        W3["Drop rejected_attributes"]:::local
        W4["prompt_attr_presence per attribute: present or absent"]:::llm
        W5["Present: add to unchecked_attributes, keep constraint"]:::local
        W6["get_attribute_values: MRCM range parents per attribute"]:::onto
        W7{"Range empty?"}:::local
        W8["prompt_attr_value: pick range option, or escape hatch"]:::llm
        W9{"Escape hatch?"}:::local
        W10["attributes[attr] = value"]:::local
        W11["rejected_attributes += attr"]:::local
        W12["update_existing_attr_values: children query plus LLM pick, repeated (diagram B)"]:::onto

        W0 -->|"domain term mapped to SCTID"| W1
        W1 -->|"anchors"| W2
        W2 -->|"candidate attributes and constraints"| W3
        W3 -->|"candidate attributes"| W4
        W4 -->|"yes"| W5
        W4 -->|"no"| W4X["Discard candidate"]:::local
        W5 -->|"unchecked_attributes"| W6
        W6 -->|"allowed value parents"| W7
        W7 -->|"yes"| W11
        W7 -->|"no, value options"| W8
        W8 -->|"answer"| W9
        W9 -->|"escape"| W11
        W9 -->|"chosen value"| W10
        W10 -->|"attributes"| W12
    end

    W12 -->|"portrait with attributes"| L1

    subgraph LOOP ["Round loop: repeat until attributes stop changing"]
        direction TB
        L1["update_anchors: repeat anchor refinement until no new anchor"]:::onto
        L2["refresh_attributes: get_attribute_suggestions for the new anchors"]:::onto
        L3["Merge ranges of known attributes; drop rejected and asked attributes"]:::local
        L4["Re-check chosen values against refreshed ranges; drop those that no longer fit"]:::local
        L5["prompt_attr_presence for new attributes only, then choose values"]:::llm
        L6{"Chosen attribute values changed?"}:::local
        L7["Reopen candidates turned down by the attribute gate"]:::local

        L1 -->|"anchors"| L2
        L2 -->|"attributes for deeper domains"| L3
        L3 --> L4
        L4 --> L5
        L5 --> L6
        L6 -->|"yes: gate may admit more"| L7
        L7 -->|"next round"| L1
    end

    L1 -.->|"details: diagram A"| DA["Anchor refinement iteration"]:::note
    L5 -.->|"details: diagram B"| DB["Attribute discovery and values"]:::note

    L6 -->|"no: fixpoint reached"| E1
    E1["remove_redundant_ancestors: drop anchors that are ancestors of other anchors"]:::onto
    E2["get_concept per anchor: fetch preferred terms"]:::onto
    E3["Write result: SCG, concept-relationship stage or JSON"]:::local
    E4(["WrappedResult"])

    E1 -->|"minimal anchor set"| E2
    E2 -->|"anchor names"| E3
    E3 --> E4

    classDef llm fill:#fde8c8,stroke:#c0701a,stroke-width:2px,color:#000
    classDef onto fill:#d6e8fb,stroke:#2a6fb5,stroke-width:2px,color:#000
    classDef local fill:#eeeeee,stroke:#666666,color:#000
    classDef note fill:#ffffff,stroke:#999999,stroke-dasharray:4 3,color:#000
```

The attribute pass in the initialisation block runs against the domain anchor
chosen first. MRCM domains nest (`parentDomain`), so a refined anchor can fall
into a sub-domain with more attributes (for example Disease under Clinical
finding, Evaluation procedure under Procedure). Each round therefore refines
the anchors, then asks the terminology server again for the attributes of the
new anchors. Attributes only accumulate with depth, so nothing is removed. Only
attributes not in `asked_attributes` reach the LLM, and each is asked about
once, including "absent" answers. Ranges of known attributes are merged with the
refreshed ones. A chosen value that no longer satisfies its refreshed range is
dropped and chosen again; otherwise it is kept. Values are refined by the
children walk only for attributes whose value is new or changed.

A new round starts only if the refresh changed the chosen attribute values
(a new accepted attribute with a value, or a re-chosen value), since those are
what the attribute gate in `check_inferred_subsumption` reads. Before that
round, candidates the gate turned down are reopened; candidates the LLM turned
down stay rejected. A refresh that finds only rejected attributes, or anchors
that go deeper inside the same domain, ends the loop. Anchors only accumulate
and every attribute is asked about once, so there is no round limit; each round
is logged at INFO.

Exit: the loop ends when a refresh leaves the attribute values unchanged. The
domain prompt has no escape hatch (`allow_escape` is `False`); an escape-hatch
answer there raises `BouzygesError`. All LLM questions go through `ask_many`,
which repeats a prompt until one answer has `ceil(min_attempts / 2)` votes (3
attempts by default means 2 identical answers); answers can also come from the
prompt cache.

Legend: orange = LLM query; blue = terminology server query (Snowstorm or
Hermes); grey = local state change or decision; dashed white = pointer to a
detail diagram.

## A. One anchor-refinement iteration

```mermaid
flowchart TD
    A0["ancestor_anchors"]:::local
    A1["get_concept_children for every anchor"]:::onto
    A2["Union of children minus current anchors"]:::local
    A3["filter_bad_descendants: ECL query for descendants of rejected_supertypes"]:::onto
    A4["Filtered-out children added to rejected_supertypes"]:::local
    A5["get_concepts: full definitions of remaining children"]:::onto
    A6{"check_inferred_subsumption"}:::onto
    A7["rejected_supertypes += child"]:::local
    A8{"Child is primitive?"}:::local
    A9["prompt_subsumption: is the term a subtype of this child?"]:::llm
    A10{"LLM answer"}:::local
    A11["new_anchors += child"]:::local
    A12{"new_anchors empty?"}:::local
    A13["ancestor_anchors union new_anchors"]:::local
    A14(["Return changed: True"])
    A15(["Return changed: False"])

    A0 -->|"anchors"| A1
    A1 -->|"candidate children"| A2
    A2 -->|"new children"| A3
    A3 -->|"children outside rejected subtrees"| A5
    A3 -->|"children under rejected parents"| A4
    A5 -->|"concepts with PPP and relationships"| A6
    A6 -->|"PPP gate or attribute gate failed"| A7
    A6 -->|"both gates passed"| A8
    A8 -->|"fully defined"| A11
    A8 -->|"primitive"| A9
    A9 --> A10
    A10 -->|"no"| A7
    A10 -->|"yes"| A11
    A11 -->|"accepted anchors"| A12
    A12 -->|"no"| A13
    A12 -->|"yes"| A15
    A13 --> A14

    classDef llm fill:#fde8c8,stroke:#c0701a,stroke-width:2px,color:#000
    classDef onto fill:#d6e8fb,stroke:#2a6fb5,stroke-width:2px,color:#000
    classDef local fill:#eeeeee,stroke:#666666,color:#000
```

Children of all current anchors are collected, and everything already known to
be wrong is removed in one ECL query before any per-child work. The two gates
inside `check_inferred_subsumption` use only the ontology:

- PPP gate: every proximal primitive parent of the candidate (from its
  authoring form, recursing through defined parents) must be an ancestor of, or
  equal to, at least one current anchor.
- Attribute gate: every relationship of the candidate (grouped or ungrouped)
  must be matched by a portrait attribute whose attribute and value are
  descendants of, or equal to, the candidate's.

Fully defined concepts that pass both gates are accepted without the LLM, since
the definition makes the classification follow. Primitive concepts that pass the
gates are only candidates (the ontology cannot prove subsumption for them), so
the LLM has the last word. Every refusal is stored in `rejected_supertypes`, which
prunes whole subtrees in later iterations. Refusals by the attribute gate are dropped again
when the chosen attribute values change; refusals by the LLM are kept.

## B. Attribute discovery and value selection

```mermaid
flowchart TD
    B1["get_attribute_suggestions: MRCM attributes for the anchors, IS A excluded"]:::onto
    B2["Remove rejected_attributes and asked_attributes; merge ranges of known ones"]:::local
    B3["prompt_attr_presence: does the term have this attribute?"]:::llm
    B4{"Present?"}:::local
    B5["asked_attributes += attr; if present: unchecked_attributes += attr, keep constraint"]:::local
    B6["Discard candidate"]:::local
    B7["get_attribute_values: parents from the range constraint"]:::onto
    B8{"Any value options?"}:::local
    B9["prompt_attr_value with escape hatch: choose range option"]:::llm
    B10{"Escape hatch?"}:::local
    B11["attributes[attr] = chosen option"]:::local
    B12["rejected_attributes += attr"]:::local
    B13["get_concept_children of current value"]:::onto
    B14{"Children exist?"}:::local
    B15["prompt_attr_value with escape hatch: choose a child"]:::llm
    B16{"Escape hatch?"}:::local
    B17["attributes[attr] = chosen child"]:::local
    B18(["Final value: most specific confirmed"])

    B1 -->|"candidate attributes"| B2
    B2 --> B3
    B3 --> B4
    B4 -->|"yes"| B5
    B4 -->|"no"| B6
    B5 -->|"each unchecked attribute"| B7
    B7 --> B8
    B8 -->|"no"| B12
    B8 -->|"yes, options"| B9
    B9 --> B10
    B10 -->|"escape"| B12
    B10 -->|"option"| B11
    B11 -->|"value to refine"| B13
    B13 --> B14
    B14 -->|"no: leaf"| B18
    B14 -->|"yes, child terms"| B15
    B15 --> B16
    B16 -->|"escape: no child fits"| B18
    B16 -->|"child"| B17
    B17 -->|"deeper value"| B13

    classDef llm fill:#fde8c8,stroke:#c0701a,stroke-width:2px,color:#000
    classDef onto fill:#d6e8fb,stroke:#2a6fb5,stroke-width:2px,color:#000
    classDef local fill:#eeeeee,stroke:#666666,color:#000
```

Candidate attributes come from the MRCM for the current anchors and are
filtered by the LLM with a yes/no question each. Attributes asked about in an
earlier round are skipped. The same steps run on every refresh round. For every attribute that
survives, the MRCM range constraint (restricted to the preferred content type)
supplies the top-level value options; the LLM chooses one or takes the escape
hatch. The chosen value is then walked down the hierarchy: at each level the LLM
picks one child or says none fits, which stops the descent. The escape hatch is
a rejection at the first choice and a stop at refinement levels.

Legend: orange = LLM query; blue = terminology server query (Snowstorm or
Hermes); grey = local state change or decision. In diagram A the diamond marked
blue is a terminology server decision (`check_inferred_subsumption`).

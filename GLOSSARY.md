# Bouzyges

Bouzyges places a medical term from another vocabulary into SNOMED CT: it finds the closest SNOMED CT concepts that are supertypes of its meaning, and the attribute values that describe it, by putting closed questions to models.

## Language

### Input

**Predicate**:
One thing from the input that Bouzyges is asked to model: the text of a medical concept, with its **Vocabulary**, **Code** and **Context**. The older word "term" is still used for this in the code, the `term` input column, the output, the window and the user documentation.
_Avoid_: Term (in this sense), source term, source concept, job, input row

**Predicate text**:
The words of a **Predicate**, whose meaning is modelled. They are what the `term` column holds and what `{term}` stands for in prompts.
_Avoid_: Term, source term

**Concept name**:
What SNOMED CT calls a **Concept**. It is never a **Predicate**, although code, run history and output call it `term` or `pt` in places.
_Avoid_: Term, description

**Vocabulary**:
The terminology or code system that a **Predicate** comes from, such as ICD-11 (`vocab` column). Elsewhere in the text, "vocabulary" may mean shared wording, which is not this.
_Avoid_: Code system

**Code**:
The identifier of a **Predicate** in its **Vocabulary**. The pair of vocabulary and code is unique in an input and identifies the predicate. A code is not an **SCTID**.
_Avoid_: Source ID, concept code

**Context**:
Everything else the input says about a **Predicate**, given to the models as background. It may be empty.
_Avoid_: Term context, extra columns

### SNOMED CT

**Concept**:
A unit of meaning in SNOMED CT.

**SCTID**:
The number that identifies a **Concept**.
_Avoid_: Code, concept ID

**Preferred term (PT)**:
The **Concept name** that is normally shown.

**Fully specified name (FSN)**:
The unambiguous **Concept name**, ending in a tag for its hierarchy, such as "(procedure)".

**Supertype**:
A **Concept** that covers everything another concept or a **Predicate** means. A **Subtype** is the reverse, and subsumption is the relation between the two.
_Avoid_: Parent (unless direct), superclass

**Child**:
A direct **Subtype** of a **Concept**; the concept is its parent.
_Avoid_: Descendant (which may be any number of steps down)

**Primitive concept**:
A **Concept** whose attributes do not suffice to say what it is, so whether it is a **Supertype** of a **Predicate** has to be asked.

**Defined concept**:
A **Concept** whose attributes suffice to say what it is, so a **Rule** can tell whether it is a **Supertype**. "Defined" here has nothing to do with an **Attribute definition**.
_Avoid_: Fully defined concept

**Attribute**:
A kind of relationship that describes a **Concept** or a **Predicate**, such as finding site or method.
_Avoid_: Relationship type

**Attribute value**:
The **Concept** that an **Attribute** points to. Together they are an attribute-value pair.

**Attribute range**:
The concepts that SNOMED CT allows as values of an **Attribute**.
_Avoid_: Options (which are what one question offers)

**MRCM**:
The Machine Readable Concept Model of SNOMED CT: which **Attributes** apply under which concepts, and their **Attribute ranges**. Its "domain" is that set of concepts, which is not an **Entry domain**.

**SNOMED CT source**:
Where Bouzyges reads SNOMED CT from: a Snowstorm or Hermes terminology server, or the files of an RF2 release.
_Avoid_: Backend, API schema, SNOMED CT server

**Release**:
The dated version of SNOMED CT that a **SNOMED CT source** serves. A **Guide edition** matches a release.
_Avoid_: Edition, which means the International or a national variant of SNOMED CT

**Editorial Guide**:
The SNOMED International manual for authoring SNOMED CT, used to explain **Attributes** to the models.

**Guide edition**:
A dated version of the **Editorial Guide**.
_Avoid_: Tag (in this sense), release

**Attribute definition**:
A short text from the **Editorial Guide** saying what an **Attribute** means. It is its first sentence, or, if compressed, a summary that the **LLM** makes of the whole section.
_Avoid_: Note, Editorial Guide context

**Drug domain**:
Pharmaceutical products and medicinal packages, whose numeric attributes Bouzyges can not handle. "Domain" here is not an **Entry domain**.

### Modelling

**Semantic portrait**:
The model of one **Predicate** as it is built up: its **Anchors** and **Attribute values**.
_Avoid_: Portrait, semantic graph

**Entry domain**:
A broad **Concept** that a **Predicate** can start from, by default Clinical finding or Procedure. Exactly one is chosen for each predicate, and the choice can not be refused.
_Avoid_: Starting concept, domain, supertype question

**Anchor**:
The traversal's word for a **Concept** established as a **Supertype** of the **Predicate**, from which the search goes on to its **Children**.
_Avoid_: Ancestor anchor, parent anchor

**Proximal ancestor**:
The ontology's word for a most specific **Supertype** in the result: no other one found lies below it. It is what remains of the **Anchors** when the traversal ends.
_Avoid_: Proximal supertype, proximal parent, focus concept, anchor (for the result)

**Candidate**:
A **Child** of an **Anchor** that is about to be judged as a **Supertype** of the **Predicate**.

**Redundant ancestor**:
An **Anchor** left out of the result because a more specific one covers it.

**Pruned concept**:
A **Candidate** dropped without a question, because it lies under a **Rejected** one.

**Accepted concept**:
A **Concept** that a model or a **Rule** judged to be a **Supertype** of the **Predicate**.

**Rejected**:
The traversal's judgement that a **Concept** is not a **Supertype** of the **Predicate**, made by a model or a **Rule**. A result that the user turns down is a **Failure (rejected)** instead.

**Present attribute**:
An **Attribute** that the **Predicate** is judged to state or necessarily imply. Its value is asked separately.

**Expression**:
The result for a **Predicate** written in SNOMED CT Compositional Grammar: its **Proximal ancestors** and attribute-value pairs, read as "a subtype of all of this".
_Avoid_: SCG (which names the grammar and an **Output format**), post-coordination

### Questions and deciders

**Question**:
A closed question about one **Predicate**. There are four kinds: the **Entry domain**, the presence of an **Attribute**, the value of an attribute, and subsumption.

**Subsumption question**:
Whether the **Predicate** is a **Subtype** of a **Candidate**. The run history files it, with the **Entry domain** question, under `supertype`.
_Avoid_: Supertype question

**Value question**:
Which **Attribute value** the **Predicate** has. A follow-up value question narrows a chosen value to one of its **Children**, and refusing all of them keeps the value.

**Options**:
The answers that a choice **Question** offers.

**Refusal**:
The answer that no option of a choice fits. A yes-or-no question answered "no" is not a refusal.
_Avoid_: Escape hatch, escape, none of the above, NONE

**Decision**:
The recorded answer to a **Question**, or a ruling a **Rule** made, with who made it.
_Avoid_: Verdict, answer (for the record)

**Decider**:
Who made a **Decision**: the **LLM**, **System One** or a **Rule**.

**Rule**:
A decision that follows from SNOMED CT itself, without asking a model.

**LLM**:
The large language model that answers **Questions** in text.
_Avoid_: Language model, model (alone, where **System One** could be meant), agent, prompter

**Provider**:
The kind of service that serves the **LLM**: OpenAI or compatible, or Azure OpenAI.
_Avoid_: Prompter

**System One**:
An optional decision model that answers closed **Questions** with probabilities and is asked before the **LLM**.
_Avoid_: S1, decision model, Jev

**Settled question**:
A **Question** that **System One** is sure enough about, judged by the **Thresholds**, so that the **LLM** is not asked.

**Cascaded question**:
A **Question** that **System One** was asked and left to the **LLM**.
_Avoid_: Escalated, passed on

**Disagreement**:
A **Cascaded question** that the **LLM** answered other than **System One** leaned.

**Thresholds**:
The probabilities that decide whether a question is **Settled**: the reject and accept bounds for yes-or-no, and the band and minimum for a choice.
_Avoid_: Noul (System One's own word for a yes-or-no question and its probability of "yes")

**Prompt**:
What a model is told when asked a **Question**. **LLM** prompts and **System One** prompts are written separately.

**State**:
What is sent about a **Predicate** along with **System One** questions. It is not a **Predicate status**.

**Answer words**:
The words by which an **LLM** answer is recognised: yes, no and **Refusal**.
_Avoid_: Special words, words

**Vote**:
Asking the **LLM** the same **Question** repeatedly until one answer has been given often enough. **System One** is asked once.
_Avoid_: Repeat prompts, prompt repetition. One asking within a vote is not an **Attempt**.

**Prompt cache**:
The stored model answers that are reused when the same **Prompt** is put again, in any **Run**. It holds answers of both the **LLM** and **System One**, which takes prompts too.
_Avoid_: Answer cache, cache

**Replayed answer**:
An answer that a **Resume** takes from the **Run history** of the same run instead of asking. It is not an answer from the **Prompt cache**.

### Runs and outcomes

**Run**:
The processing of one input with one set of settings, together with any later **Resumes** of it.
_Avoid_: Job (also used in "run the job")

**Attempt**:
One processing of a **Predicate** by a **Run** or a **Resume**.

**Outcome**:
How a finished **Attempt** left a **Predicate**: **Done** or **Failed**.
_Avoid_: Result (which is only what a **Done** predicate has)

**Done**:
The **Outcome** of a **Predicate** that has a **Result**.

**Failed**:
The **Outcome** of a **Predicate** that has no **Result**, with the reason. Failures are not an expected part of a **Run**.

**Stopped**:
An **Attempt**, or a **Run**, ended before finishing, by the user or because the run could not go on. It is not an **Outcome**: a predicate never finished is just stopped, while a stopped **Retry** leaves the predicate **Failed** with the reason that led to the retry.
_Avoid_: Cancelled, aborted (these say why it stopped)

**Pending predicate**:
A **Predicate** with no **Outcome**.
_Avoid_: Unfinished

**Completed run**:
A **Run** with no **Pending predicate**: every predicate is **Done** or **Failed**. Its output file is written then.
_Avoid_: Finished run, successful run (it may hold failures)

**Result**:
What a **Done** predicate ends with: its **Proximal ancestors**, attribute-value pairs and **Expression**.

**Failure (rejected)**:
A **Failed** outcome that the user imposed on a **Result** after seeing it. It is unrelated to **Rejected**, and to a service turning down a request or an API key.
_Avoid_: Rejected (which is the traversal's judgement)

**Retry**:
A new **Attempt** at a **Failed** predicate, including a **Failure (rejected)**.
_Avoid_: Re-run. The automatic repeating of a request after a short outage is a request retry, not this.

**Resume**:
Continuing a **Run** to make **Attempts** at the predicates that are not **Done**.
_Avoid_: Restart

**Run directory**:
The folder of one **Run**, with its output, log and **Run history**. It is how a run is opened and resumed.

**Run history**:
The record, in order of happening, of what was asked, decided and finished in a **Run**.
_Avoid_: History file, records, log (the log is a separate diagnostic text)

**Statistics**:
Figures on a finished **Run**: requests and tokens, who decided, and **Disagreements**. Decisions of every **Predicate** count, from one **Attempt** each: the one that gave its **Outcome**, else the latest. Requests and tokens count all attempts. They are not an account of costs.

**Output format**:
The layout of **Results**: JSON, SCG (a table of **Expressions**), CRS (OMOP Concept Relationship Stage, "Is a" rows from code to **Proximal ancestor**), or none for the run itself ("Decide later", `history_only`).

**Export**:
Producing output from the **Run history** after a **Run**, in any **Output format**.

### In the window

**Run screen**:
Where a **Run** is watched, opened or resumed.

**Result screen**:
Where a **Completed run** is reviewed: its predicates, **Statistics** and **Export**, with rejecting and **Retry**.

**Run status**:
What the **Run screen** says about the run as a whole, such as ready, under way, stopping or finished. It is not the **Predicate status**.

**"Bouzy"**:
The **Run status** of a run under way, shown as "Status: Bouzy (stage)". The spelling is intentional, a play on the program's name: do not "fix" it to "Busy".

**Predicate status**:
Where a **Predicate** stands in the window: waiting, running, done, failed or stopped, and pending for a waiting or running one in a run that is not under way.
_Avoid_: State

**Step**:
Ambiguous, so qualify it. A **Setup step** is one page of settings before a **Run**; a **Current step** is what is being done about one predicate, in the run screen's "Step" column.

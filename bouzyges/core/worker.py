import asyncio
from collections import Counter
import dataclasses
import datetime
import os
import re
from collections.abc import AsyncIterator, Callable, Iterable, Sequence
from typing import TYPE_CHECKING

from bouzyges.decider import (
    ATTRIBUTE,
    SUBSUMPTION,
    SUPERTYPE,
    VALUE,
    Decider,
    LLMDecider,
    Question,
    Verdict,
)
from bouzyges.file_io import FileWriter
from bouzyges.history import Answers, History, concept_ref
from bouzyges.models import (
    AttributeConstraints,
    Concept,
    SemanticPortrait,
    WrappedResult,
)
from bouzyges.parameters import PARAMS
from bouzyges.snomed.editorial_guide import EditorialGuide
from bouzyges.utils.constants import NULL_ANSWER
from bouzyges.utils.exceptions import (
    BouzygesError,
    OutputError,
)
from bouzyges.utils.types import (
    SCTID,
    EscapeHatch,
    SCTDescription,
)

if TYPE_CHECKING:
    from .bouzyges import Bouzyges


def _is_null_answer(answer: object) -> bool:
    """\
Whether a prompter answer is null-like: the escape sentinel or its word.
"""
    return isinstance(answer, EscapeHatch) or answer == EscapeHatch.WORD


def _merge_constraints(
    known: AttributeConstraints, refreshed: AttributeConstraints
) -> AttributeConstraints:
    """\
Merge constraints obtained from deeper anchors into the known ones.
"""
    return dataclasses.replace(
        known,
        attribute_domain=known.attribute_domain | refreshed.attribute_domain,
        attribute_range=known.attribute_range | refreshed.attribute_range,
    )


class BouzygesWorker:
    """\
Worker thread for the Bouzyges system, performing the main logic. on a single
source term.
"""

    # Source of attribute definitions, if turned on
    __guide: EditorialGuide | None = None
    history = History()
    # Answers recorded before the run was resumed
    answers = Answers()
    # Answers the questions, by default by asking the prompter
    decider: Decider | None = None
    # Its earlier result was rejected, and may be in the output file
    rejected = False
    replaces: str | None = None
    """The expression that was rejected"""

    def __init__(
        self, idx: int, portrait: SemanticPortrait, bouzyges: Bouzyges
    ):
        self.source_term = portrait.source_term
        self.portrait = portrait
        # Supertypes the LLM turned down: never asked again, unlike those
        # turned down by the attribute gate
        self.__llm_rejected: set[SCTID] = set(portrait.rejected_supertypes)

        term_abbrev = "".join(
            map(
                lambda w: w[0].upper(),
                filter(
                    None,
                    (re.sub(r"\W", "", w) for w in self.source_term.split()),
                ),
            )
        )
        self.logger = bouzyges.logger.getChild(f"Worker {idx}:{term_abbrev}")
        self.snomed = bouzyges.snomed
        self.prompter = bouzyges.prompter
        self.decider = getattr(bouzyges, "decider", None)
        self.__guide = bouzyges.guide
        self.history = bouzyges.history.for_job(portrait.job_id)
        self.answers = bouzyges.answers.get(portrait.job_id, Answers())
        self.__mrcm_entries = bouzyges.snomed.mrcm_entries

        self.logger.info(f"Worker for '{self.source_term}' is ready")
        self.writer = FileWriter(
            os.path.join(bouzyges.run_dir, PARAMS.write.file),
            write_parameters=PARAMS.write,
            format=PARAMS.format,
            append=True,
            logger=self.logger,
        )

    def forget_rejected(self) -> None:
        """Take out of the output the result that this run replaces."""
        if self.rejected:
            self.writer.remove_result(self.portrait, self.replaces)

    async def run(self, report_progress) -> WrappedResult:
        """\
Run the worker thread.
"""
        start_time = datetime.datetime.now()
        self.logger.info(f"Started at: {start_time}")
        try:
            with self.history.current():
                return await self._run(report_progress)
        except Exception as e:
            self.logger.error(f"An error occurred: {e}", exc_info=e)
            raise
        finally:
            self.logger.info(
                f"Time taken (s): "
                f"{(datetime.datetime.now() - start_time).total_seconds()}"
            )
            self.__decider().report_usage()

    async def _run(self, report_progress) -> WrappedResult:
        await self.initialize_supertypes()
        await self.populate_attribute_candidates()
        await self.populate_unchecked_attributes()
        await self.update_existing_attr_values()

        # Anchors and attributes feed each other: refined anchors can fall
        # into a MRCM sub-domain with more attributes, and accepted attributes
        # open the gate for more specific anchors. Repeat until the attributes
        # stop changing; anchors only accumulate, and every attribute is asked
        # about once, so this ends by itself.
        round_ = 0
        while True:
            round_ += 1
            await self.update_anchors()
            attributes_changed = await self.refresh_attributes()
            self.logger.info(
                f"Round {round_} for {self.source_term}: attributes "
                + ("changed" if attributes_changed else "unchanged")
            )
            if not attributes_changed:
                break
            # The attribute gate may admit what it turned down before
            self.portrait.rejected_supertypes = set(self.__llm_rejected)

        anchored = set(self.portrait.ancestor_anchors)
        await self.snomed.remove_redundant_ancestors(self.portrait)
        for sctid in sorted(anchored - self.portrait.ancestor_anchors):
            self.history.decision(
                "rule",
                "supertype",
                False,
                reason="redundant_ancestor",
                concept={"id": sctid},
            )

        # Log resulting supertypes
        attr_message = []
        attr_message += [f"'{self.source_term}' Attributes:"]
        for attribute, value in self.portrait.attributes.items():
            attr_message.append(f" - {attribute}={value}")
        self.logger.info("\n".join(attr_message))

        supr_message = []
        supr_message += [f"'{self.source_term}' Supertypes:"]
        anchors: dict[SCTID, SCTDescription] = {}

        async def get_anchor_info(anchor):
            concept = await self.snomed.get_concept(anchor)
            supr_message.append(f" - {concept.sctid} {concept.pt}")
            anchors[concept.sctid] = concept.pt

        await asyncio.gather(
            *map(get_anchor_info, self.portrait.ancestor_anchors)
        )
        self.logger.info("\n".join(supr_message))

        attributes = self.portrait.attributes
        named = await self.snomed.get_concepts(
            {*attributes.keys(), *attributes.values()}
        )
        result = WrappedResult(
            self.portrait,
            anchors,
            {sctid: concept.pt for sctid, concept in named.items()},
        )
        self.logger.info("Worker finished, writing result")
        try:
            self.forget_rejected()
            await self.writer.write_chosen([result], self.snomed)
        except (OSError, ValueError) as e:
            # No fault of the term: the output itself can not be written
            raise OutputError(f"Could not write to the output: {e}") from e
        report_progress(self)
        return result

    async def __attribute_note(self, attribute: SCTDescription) -> str | None:
        """\
Editorial Guide definition of the attribute, for the domain of the term.
"""
        if self.__guide is None:
            return None
        domains = [
            entry.term
            for entry in self.__mrcm_entries
            if any(
                [
                    await self.snomed.is_concept_descendant_of(
                        anchor, entry.sctid
                    )
                    for anchor in sorted(self.portrait.ancestor_anchors)
                ]
            )
        ]
        return await self.__guide.note(attribute, domains)

    def __attribute_ref(self, attribute: SCTID) -> dict:
        constraints = self.portrait.relevant_constraints[attribute]
        return concept_ref(attribute, constraints.pt)

    def __decider(self) -> Decider:
        return self.decider or LLMDecider(self.prompter)

    def __decide(
        self, questions: Sequence[Question], asking: Callable[[int], None]
    ) -> AsyncIterator[tuple[int, Verdict]]:
        context = self.portrait.context
        return self.__decider().decide(
            self.source_term,
            "; ".join(context) if context else None,
            questions,
            asking,
        )

    @staticmethod
    def __replayed(recorded: dict, answer) -> Verdict:
        return Verdict(
            answer,
            recorded.get("by", "llm"),
            recorded.get("s1"),
            replayed=True,
        )

    def __enter_domain(self, sctid: SCTID) -> None:
        """Start the walk of the term from one of the entry domains."""
        fsn = next(
            concept.fsn
            for concept in self.snomed.entry_domains
            if concept.sctid == sctid
        )
        # The semantic tag only repeats the name
        self.portrait.domain = fsn.rsplit(" (", 1)[0]
        self.portrait.ancestor_anchors.add(sctid)

    async def initialize_supertypes(self):
        """\
Initialize supertypes for all terms to start building portraits.
"""
        if self.portrait.ancestor_anchors:
            raise BouzygesError(
                "Should not happen: ancestor anchors are set, "
                "and yet initialize_supertypes is called"
            )

        domains = self.snomed.entry_domains
        # Terms can repeat across hierarchies: tell those apart by the FSN
        repeated = Counter(concept.pt for concept in domains)
        supertypes_decode = {
            concept.fsn if repeated[concept.pt] > 1 else concept.pt: (
                concept.sctid
            )
            for concept in domains
        }
        options = sorted(supertypes_decode.values())
        if len(options) == 1:
            ((term, supertype),) = supertypes_decode.items()
            self.__enter_domain(supertype)
            self.history.decision(
                "rule",
                "supertype",
                True,
                reason="only_entry_domain",
                concept=concept_ref(supertype, term),
                parents=[],
                options=options,
            )
            return
        verdict: Verdict
        if recorded := self.answers.take("supertype", options=options):
            verdict = self.__replayed(
                recorded,
                next(
                    SCTDescription(term)
                    for term, sctid in supertypes_decode.items()
                    if sctid == recorded["concept"]["id"]
                ),
            )
        else:
            question = Question(SUPERTYPE, options=supertypes_decode)
            async for _, verdict in self.__decide(
                [question],
                lambda _: self.history.write("asking", question="supertype"),
            ):
                pass
        supertype_term = verdict.answer
        if _is_null_answer(supertype_term):
            raise BouzygesError(
                "Should not happen: null-like response from prompter; "
                "did the Prompter inject the escape hatch?"
            )
        match supertype_term:
            case SCTDescription(answer_term):
                supertype = supertypes_decode[answer_term]
                self.logger.info(
                    f"Assuming {self.source_term} is {answer_term}"
                )
                self.__enter_domain(supertype)
                self.history.decision(
                    verdict.by,
                    "supertype",
                    True,
                    concept=concept_ref(supertype, answer_term),
                    parents=[],
                    options=options,
                    **verdict.recorded_with(),
                )

    async def populate_attribute_candidates(self) -> set[SCTID]:
        """\
Ask about attributes not asked yet. Return the already accepted attributes
whose range changed with the current anchors.
"""
        attributes: dict[
            SCTID, AttributeConstraints
        ] = await self.snomed.get_attribute_suggestions(
            self.portrait.ancestor_anchors
        )

        # Merge the ranges of attributes we already know
        changed_ranges: set[SCTID] = set()
        for sctid, attribute in attributes.items():
            known = self.portrait.relevant_constraints.get(sctid)
            if known is None:
                continue
            merged = _merge_constraints(known, attribute)
            if merged.attribute_range != known.attribute_range:
                changed_ranges.add(sctid)
            self.portrait.relevant_constraints[sctid] = merged

        # Remove previously rejected and already asked attributes
        for attribute in (
            self.portrait.rejected_attributes | self.portrait.asked_attributes
        ):
            attributes.pop(attribute, None)

        possible_message = []
        possible_message.append("Possible attributes for: " + self.source_term)
        for sctid, attribute in attributes.items():
            possible_message.append(f" - {sctid} {attribute.pt}")
        self.logger.debug("\n".join(possible_message))

        # Confirm the attributes
        await self.__confirm_attributes(list(attributes.values()))

        # Remember the constraints
        for sctid, attribute in attributes.items():
            if sctid not in self.portrait.unchecked_attributes:
                continue
            self.portrait.relevant_constraints[sctid] = attribute

        return changed_ranges

    async def __confirm_attributes(
        self, attributes: list[AttributeConstraints]
    ) -> None:
        def apply(attribute: AttributeConstraints, verdict: Verdict) -> None:
            accept = bool(verdict.answer)
            self.logger.info(
                f"{attribute.sctid} {attribute.pt}: " + "Present"
                if accept
                else "Not present"
            )
            self.history.decision(
                verdict.by,
                "attribute",
                accept,
                attribute=concept_ref(attribute.sctid, attribute.pt),
                parents=sorted(self.portrait.ancestor_anchors),
                **verdict.recorded_with(),
            )
            self.portrait.asked_attributes.add(attribute.sctid)
            if accept:
                self.portrait.unchecked_attributes.add(attribute.sctid)

        pending: list[AttributeConstraints] = []
        for attribute in attributes:
            recorded = self.answers.take(
                "attribute",
                attribute=attribute.sctid,
                parents=self.portrait.ancestor_anchors,
            )
            if recorded:
                apply(
                    attribute,
                    self.__replayed(recorded, recorded["accepted"]),
                )
            else:
                pending.append(attribute)

        def asking(index: int) -> None:
            attribute = pending[index]
            self.history.write(
                "asking",
                question="attribute",
                attribute=concept_ref(attribute.sctid, attribute.pt),
            )

        questions = [
            Question(
                ATTRIBUTE,
                attribute.pt,
                note=await self.__attribute_note(attribute.pt),
            )
            for attribute in pending
        ]
        async for index, verdict in self.__decide(questions, asking):
            apply(pending[index], verdict)

    async def refresh_attributes(self) -> bool:
        """\
Discover attributes that apply to the current anchors and ask about the new
ones. Return True if the chosen attribute values changed.
"""
        before = dict(self.portrait.attributes)
        changed_ranges = await self.populate_attribute_candidates()

        # A chosen value must still satisfy the refreshed range
        for attribute in changed_ranges & before.keys():
            allowed = await self.snomed.get_attribute_values(
                self.portrait, attribute
            )
            value = self.portrait.attributes[attribute]
            for parent in allowed:
                if await self.snomed.is_concept_descendant_of(value, parent):
                    break
            else:
                self.history.decision(
                    "rule",
                    "value",
                    False,
                    reason="out_of_range",
                    attribute=self.__attribute_ref(attribute),
                    concept={"id": value},
                )
                del self.portrait.attributes[attribute]
                self.portrait.unchecked_attributes.add(attribute)

        await self.populate_unchecked_attributes()
        await self.update_existing_attr_values(
            attribute
            for attribute, value in self.portrait.attributes.items()
            if before.get(attribute) != value
        )
        return self.portrait.attributes != before

    def __asking_value(self, attribute: SCTID) -> None:
        self.history.write(
            "asking",
            question="value",
            attribute=self.__attribute_ref(attribute),
        )

    async def __value_question(
        self,
        attribute: SCTID,
        options: Iterable[SCTDescription],
        current: SCTID | None = None,
    ) -> Question:
        pt = self.portrait.relevant_constraints[attribute].pt
        return Question(
            VALUE,
            pt,
            options,
            note=await self.__attribute_note(pt),
            current=None
            if current is None
            else (await self.snomed.get_concept(current)).pt,
        )

    async def populate_unchecked_attributes(self) -> None:
        rejected: set[SCTID] = set()

        def apply(
            attribute: SCTID,
            values_options: dict[SCTID, SCTDescription],
            verdict: Verdict,
        ) -> None:
            options = sorted(values_options)
            attribute_ref = self.__attribute_ref(attribute)
            value_term = verdict.answer
            if _is_null_answer(value_term):
                self.history.decision(
                    verdict.by,
                    "value",
                    False,
                    attribute=attribute_ref,
                    concept=None,
                    parents=[],
                    options=options,
                    **verdict.recorded_with(),
                )
                # Choosing no attribute on initial prompt
                # means rejection
                rejected.add(attribute)
                return

            match value_term:
                case SCTDescription(answer_term):
                    sctid = next(
                        (
                            SCTID(sctid)
                            for sctid, term in values_options.items()
                            if term == answer_term
                        ),
                        None,
                    )
                    if sctid is None:
                        raise BouzygesError(
                            f"Prompter answered '{answer_term}' for "
                            f"{attribute}, which is not among the options"
                        )
                    self.portrait.attributes[attribute] = sctid
                    self.history.decision(
                        verdict.by,
                        "value",
                        True,
                        attribute=attribute_ref,
                        concept=concept_ref(sctid, answer_term),
                        parents=[],
                        options=options,
                        **verdict.recorded_with(),
                    )

        pending: list[tuple[SCTID, dict[SCTID, SCTDescription]]] = []
        for attribute in self.portrait.unchecked_attributes:
            self.logger.debug(f"Attribute: {attribute}")
            # Get possible attribute values
            values_options: dict[
                SCTID, SCTDescription
            ] = await self.snomed.get_attribute_values(self.portrait, attribute)
            self.logger.debug(f"Values: {values_options}")

            if not values_options:
                # No valid values for this attribute and parent combination
                rejected.add(attribute)
                self.history.decision(
                    "rule",
                    "attribute",
                    False,
                    reason="no_values",
                    attribute=self.__attribute_ref(attribute),
                )
                continue
            else:
                possible_message = []
                possible_message.append(
                    f"Possible values for {attribute} in {self.source_term}"
                )
                for value in values_options:
                    possible_message.append(
                        f" - {value} {values_options[value]}"
                    )
                self.logger.debug("\n".join(possible_message))

            recorded = self.answers.take(
                "value", attribute=attribute, options=sorted(values_options)
            )
            if recorded:
                answer = (
                    values_options[recorded["concept"]["id"]]
                    if recorded["accepted"]
                    else NULL_ANSWER
                )
                apply(
                    attribute,
                    values_options,
                    self.__replayed(recorded, answer),
                )
            else:
                pending.append((attribute, values_options))

        # Prompt for the values
        questions = [
            await self.__value_question(attribute, values_options.values())
            for attribute, values_options in pending
        ]
        async for index, verdict in self.__decide(
            questions, lambda i: self.__asking_value(pending[i][0])
        ):
            apply(*pending[index], verdict)

        self.portrait.rejected_attributes |= rejected
        # All are seen by now
        self.portrait.unchecked_attributes = set()

    async def update_existing_attr_values(
        self, only: Iterable[SCTID] | None = None
    ) -> None:
        """\
Update existing attribute values with the most precise descendant for all terms.
Limited to the `only` attributes if given. All attributes go down one level of
the hierarchy at a time, so that their questions can be answered together.
"""
        only = None if only is None else set(only)
        new_attributes = {
            attribute: value
            for attribute, value in self.portrait.attributes.items()
            if only is None or attribute in only
        }
        # Attributes whose value may still have a better child
        frontier = list(new_attributes)

        def apply(
            attribute: SCTID,
            children: dict[SCTID, SCTDescription],
            verdict: Verdict,
        ) -> None:
            descriptions = {v: k for k, v in children.items()}
            value_term = verdict.answer
            accepted = not isinstance(value_term, EscapeHatch)
            self.history.decision(
                verdict.by,
                "value",
                accepted,
                attribute=self.__attribute_ref(attribute),
                concept=concept_ref(descriptions[value_term], value_term)
                if accepted
                else None,
                parents=[new_attributes[attribute]],
                options=sorted(children),
                **verdict.recorded_with(),
            )
            # Otherwise, none of the children are correct
            if accepted:
                new_attributes[attribute] = descriptions[value_term]
                frontier.append(attribute)

        while frontier:
            level, frontier = frontier, []
            pending: list[tuple[SCTID, dict[SCTID, SCTDescription]]] = []
            for attribute in level:
                # Get children of the current value
                children = await self.snomed.get_concept_children(
                    new_attributes[attribute]
                )
                if not children:
                    # Leaf node
                    continue
                recorded = self.answers.take(
                    "value",
                    attribute=attribute,
                    parents=[new_attributes[attribute]],
                    options=children,
                )
                if recorded:
                    answer = (
                        children[recorded["concept"]["id"]]
                        if recorded["accepted"]
                        else NULL_ANSWER
                    )
                    apply(
                        attribute,
                        children,
                        self.__replayed(recorded, answer),
                    )
                else:
                    pending.append((attribute, children))

            # Prompt for the most precise values
            questions = [
                await self.__value_question(
                    attribute,
                    {v: k for k, v in children.items()},
                    new_attributes[attribute],
                )
                for attribute, children in pending
            ]
            async for index, verdict in self.__decide(
                questions, lambda i: self.__asking_value(pending[i][0])
            ):
                apply(*pending[index], verdict)

        self.portrait.attributes.update(new_attributes)

    async def update_anchors(self) -> bool:
        i = 0
        ancestors_changed = True
        while ancestors_changed:
            ancestors_changed = await self.__update_anchor()
            i += ancestors_changed
        self.logger.info(
            f"Updated {self.source_term} anchors in {i} iterations."
        )
        return i > 0

    async def __update_anchor(self) -> bool:
        """\
Update the ancestor anchors for one term to more precise children. Performs a
single iteration. Return True if the parent anchors have changed, False
otherwise.
"""
        new_anchors = set()

        # Gather all children of currently known descendants:
        all_children: set[SCTID] = set()
        # The anchors that each is a child of
        parents: dict[SCTID, list[SCTID]] = {}
        for anchor in self.portrait.ancestor_anchors:
            # Get all immediate descendants
            children_set: set[SCTID] = set(
                await self.snomed.get_concept_children(anchor)
            )
            all_children |= children_set
            for child_id in children_set:
                parents.setdefault(child_id, []).append(anchor)

        self.logger.debug(f"Filtering {len(all_children)} children")
        # Remove verbatim known ancestors
        all_children -= self.portrait.ancestor_anchors

        # Filter previously rejected ancestors including meta-ancestors
        remaining = await self.snomed.filter_bad_descendants(
            children=all_children,
            bad_parents=self.portrait.rejected_supertypes,
        )

        pruned = all_children - remaining - self.portrait.rejected_supertypes
        if self.history.path and self.history.rules and pruned:
            # Only the history needs their names
            names = await self.snomed.get_concepts(pruned)
            for sctid in sorted(pruned):
                self.history.decision(
                    "rule",
                    "supertype",
                    False,
                    reason="descendant_of_rejected",
                    concept=concept_ref(sctid, names[sctid].pt),
                    parents=sorted(parents[sctid]),
                )

        # Save the rejected children as rejected supertypes
        self.portrait.rejected_supertypes.update(all_children - remaining)

        good_children: dict[SCTID, Concept] = await self.snomed.get_concepts(
            remaining
        )

        self.logger.debug(f"Filtered to {len(good_children)}")

        if good_children:
            self.history.write(
                "candidates",
                concepts=[
                    concept_ref(child.sctid, child.pt)
                    | {"parents": sorted(parents[child.sctid])}
                    for child in good_children.values()
                ],
            )

        # Iterate over descendants and ask LLM/SNOMED server if to include them
        # to the new anchors
        def accept(child: Concept) -> None:
            # Child is confirmed by ontology inference and the agent
            self.logger.debug(
                f"Adding {child.sctid} {child.pt} as a new ancestor"
            )
            new_anchors.add(child.sctid)

        def apply(child: Concept, verdict: Verdict) -> None:
            accepted = bool(verdict.answer)
            self.history.decision(
                verdict.by,
                "supertype",
                accepted,
                concept=concept_ref(child.sctid, child.pt),
                parents=sorted(parents[child.sctid]),
                **verdict.recorded_with(),
            )
            if accepted:
                accept(child)
                return
            self.logger.debug(
                f"{child.sctid} {child.pt} is not a supertype of "
                f"{self.source_term} according to the agent"
            )
            self.portrait.rejected_supertypes.add(child.sctid)
            self.__llm_rejected.add(child.sctid)

        pending: list[Concept] = []
        for child in good_children.values():
            # Rules and recorded answers never suspend: let the window redraw
            await asyncio.sleep(0)
            is_inferrable_supertype: bool = (
                await self.snomed.check_inferred_subsumption(
                    child, self.portrait
                )
            )

            if not is_inferrable_supertype:
                self.logger.debug(
                    f"{child.sctid} {child.pt} can not be inferred as a "
                    f"supertype of {self.source_term}"
                )
                self.portrait.rejected_supertypes.add(child.sctid)
                self.history.decision(
                    "rule",
                    "supertype",
                    False,
                    reason="attribute_mismatch",
                    concept=concept_ref(child.sctid, child.pt),
                    parents=sorted(parents[child.sctid]),
                )
                continue

            # Primitive concepts must be confirmed by the LLM
            if child.defined:
                self.history.decision(
                    "rule",
                    "supertype",
                    True,
                    reason="attribute_match",
                    concept=concept_ref(child.sctid, child.pt),
                    parents=sorted(parents[child.sctid]),
                )
                accept(child)
                continue

            recorded = self.answers.take(
                "supertype",
                concept=child.sctid,
                parents=parents[child.sctid],
            )
            if recorded:
                apply(child, self.__replayed(recorded, recorded["accepted"]))
            else:
                pending.append(child)

        def asking(index: int) -> None:
            child = pending[index]
            self.history.write(
                "asking",
                question="supertype",
                concept=concept_ref(child.sctid, child.pt),
                parents=sorted(parents[child.sctid]),
            )

        questions = [
            Question(SUBSUMPTION, child.pt, domain=self.portrait.domain)
            for child in pending
        ]
        async for index, verdict in self.__decide(questions, asking):
            apply(pending[index], verdict)

        if not new_anchors:
            self.logger.debug("No new ancestors found")
            return False

        # Update the anchor set with the new one
        self.logger.debug(f"New ancestors: {new_anchors}")
        self.portrait.ancestor_anchors |= new_anchors
        return True


# https://stackoverflow.com/questions/28655198/best-way-to-display-logs-in-pyqt

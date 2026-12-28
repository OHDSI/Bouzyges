import asyncio
from collections import Counter
import dataclasses
import datetime
import json
import os
import re
from collections.abc import Iterable
from typing import TYPE_CHECKING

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
            self.prompter.report_usage()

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
            await asyncio.sleep(0.05)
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
        await asyncio.sleep(0.05)
        self.logger.info("\n".join(supr_message))

        result = WrappedResult(self.portrait, anchors)
        self.logger.info("Worker finished, writing result")
        try:
            await self.writer.write_chosen([result], self.snomed)
        except (OSError, json.JSONDecodeError) as e:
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
            self.portrait.ancestor_anchors.add(supertype)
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
        recorded = self.answers.take("supertype", options=options)
        if recorded:
            supertype_term = next(
                SCTDescription(term)
                for term, sctid in supertypes_decode.items()
                if sctid == recorded["concept"]["id"]
            )
        else:
            self.history.write("asking", question="supertype")
            supertype_term = await self.prompter.prompt_supertype(
                self.source_term,
                supertypes_decode,
                False,
                "; ".join(self.portrait.context)
                if self.portrait.context
                else None,
            )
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
                self.portrait.ancestor_anchors.add(supertype)
                self.history.decision(
                    "llm",
                    "supertype",
                    True,
                    concept=concept_ref(supertype, answer_term),
                    parents=[],
                    options=options,
                    replayed=recorded is not None,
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
        for attribute in attributes.values():
            recorded = self.answers.take(
                "attribute",
                attribute=attribute.sctid,
                parents=self.portrait.ancestor_anchors,
            )
            if not recorded:
                self.history.write(
                    "asking",
                    question="attribute",
                    attribute=concept_ref(attribute.sctid, attribute.pt),
                )
            accept: bool = (
                recorded["accepted"]
                if recorded
                else await self.prompter.prompt_attr_presence(
                    self.source_term,
                    attribute.pt,
                    "; ".join(self.portrait.context)
                    if self.portrait.context
                    else None,
                    attribute_context=await self.__attribute_note(attribute.pt),
                )
            )
            self.logger.info(
                f"{attribute.sctid} {attribute.pt}: " + "Present"
                if accept
                else "Not present"
            )

            self.history.decision(
                "llm",
                "attribute",
                accept,
                attribute=concept_ref(attribute.sctid, attribute.pt),
                parents=sorted(self.portrait.ancestor_anchors),
                replayed=recorded is not None,
            )
            self.portrait.asked_attributes.add(attribute.sctid)
            if accept:
                self.portrait.unchecked_attributes.add(attribute.sctid)

        # Remember the constraints
        for sctid, attribute in attributes.items():
            if sctid not in self.portrait.unchecked_attributes:
                continue
            self.portrait.relevant_constraints[sctid] = attribute

        return changed_ranges

    async def refresh_attributes(self) -> bool:
        """\
Discover attributes that apply to the current anchors and ask about the new
ones. Return True if the chosen attribute values changed.
"""
        before = dict(self.portrait.attributes)
        changed_ranges = await self.populate_attribute_candidates()

        # A chosen value must still satisfy the refreshed range
        for attribute in changed_ranges & before.keys():
            allowed = self.snomed.get_attribute_values(self.portrait, attribute)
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

    async def populate_unchecked_attributes(self) -> None:
        rejected = set()
        for attribute in self.portrait.unchecked_attributes:
            self.logger.debug(f"Attribute: {attribute}")
            # Get possible attribute values
            values_options: dict[SCTID, SCTDescription] = (
                self.snomed.get_attribute_values(self.portrait, attribute)
            )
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

            # Prompt for the value
            options = sorted(values_options)
            recorded = self.answers.take(
                "value", attribute=attribute, options=options
            )
            value_term: SCTDescription | EscapeHatch
            if recorded:
                value_term = (
                    values_options[recorded["concept"]["id"]]
                    if recorded["accepted"]
                    else NULL_ANSWER
                )
            else:
                self.history.write(
                    "asking",
                    question="value",
                    attribute=self.__attribute_ref(attribute),
                )
                value_term = await self.prompter.prompt_attr_value(
                    self.source_term,
                    self.portrait.relevant_constraints[attribute].pt,
                    values_options.values(),
                    "; ".join(self.portrait.context)
                    if self.portrait.context
                    else None,
                    attribute_context=await self.__attribute_note(
                        self.portrait.relevant_constraints[attribute].pt
                    ),
                    allow_escape=True,
                )

            attribute_ref = self.__attribute_ref(attribute)
            if _is_null_answer(value_term):
                self.history.decision(
                    "llm",
                    "value",
                    False,
                    attribute=attribute_ref,
                    concept=None,
                    parents=[],
                    options=options,
                    replayed=recorded is not None,
                )
                # Choosing no attribute on initial prompt
                # means rejection
                rejected.add(attribute)
                continue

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
                        "llm",
                        "value",
                        True,
                        attribute=attribute_ref,
                        concept=concept_ref(sctid, answer_term),
                        parents=[],
                        options=options,
                        replayed=recorded is not None,
                    )

        self.portrait.rejected_attributes |= rejected
        # All are seen by now
        self.portrait.unchecked_attributes = set()

    async def update_existing_attr_values(
        self, only: Iterable[SCTID] | None = None
    ) -> None:
        """\
Update existing attribute values with the most precise descendant for all terms.
Limited to the `only` attributes if given.
"""
        new_attributes = {}
        only = None if only is None else set(only)
        for attribute, value in self.portrait.attributes.items():
            if only is not None and attribute not in only:
                continue
            new_attributes[attribute] = value
            while True:
                # Get children of the current value
                children = await self.snomed.get_concept_children(
                    new_attributes[attribute]
                )
                if not children:
                    # Leaf node
                    break

                descriptions = {v: k for k, v in children.items()}

                # Prompt for the most precise value
                recorded = self.answers.take(
                    "value",
                    attribute=attribute,
                    parents=[new_attributes[attribute]],
                    options=children,
                )
                value_term: SCTDescription | EscapeHatch
                if recorded:
                    value_term = (
                        children[recorded["concept"]["id"]]
                        if recorded["accepted"]
                        else NULL_ANSWER
                    )
                else:
                    self.history.write(
                        "asking",
                        question="value",
                        attribute=self.__attribute_ref(attribute),
                    )
                    value_term = await self.prompter.prompt_attr_value(
                        self.source_term,
                        attribute=self.portrait.relevant_constraints[
                            attribute
                        ].pt,
                        options=descriptions,
                        term_context="; ".join(self.portrait.context)
                        if self.portrait.context
                        else None,
                        attribute_context=await self.__attribute_note(
                            self.portrait.relevant_constraints[attribute].pt
                        ),
                        allow_escape=True,
                    )

                accepted = not isinstance(value_term, EscapeHatch)
                self.history.decision(
                    "llm",
                    "value",
                    accepted,
                    attribute=self.__attribute_ref(attribute),
                    concept=concept_ref(descriptions[value_term], value_term)
                    if accepted
                    else None,
                    parents=[new_attributes[attribute]],
                    options=sorted(children),
                    replayed=recorded is not None,
                )
                if not accepted:
                    # None of the children are correct
                    break

                new_attributes[attribute] = descriptions[value_term]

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
        for child in good_children.values():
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
            primitive = not child.defined
            if primitive:
                source_term_context = (
                    "; ".join(self.portrait.context)
                    if self.portrait.context
                    else None
                )

                recorded = self.answers.take(
                    "supertype",
                    concept=child.sctid,
                    parents=parents[child.sctid],
                )
                if not recorded:
                    self.history.write(
                        "asking",
                        question="supertype",
                        concept=concept_ref(child.sctid, child.pt),
                        parents=sorted(parents[child.sctid]),
                    )
                accepted = (
                    recorded["accepted"]
                    if recorded
                    else await self.prompter.prompt_subsumption(
                        self.portrait.source_term,
                        prospective_supertype=child.pt,
                        term_context=source_term_context,
                    )
                )
                self.history.decision(
                    "llm",
                    "supertype",
                    accepted,
                    concept=concept_ref(child.sctid, child.pt),
                    parents=sorted(parents[child.sctid]),
                    replayed=recorded is not None,
                )
                if not accepted:
                    self.logger.debug(
                        f"{child.sctid} {child.pt} is not a supertype of "
                        f"{self.source_term} according to the agent"
                    )
                    self.portrait.rejected_supertypes.add(child.sctid)
                    self.__llm_rejected.add(child.sctid)
                    continue
            else:
                self.history.decision(
                    "rule",
                    "supertype",
                    True,
                    reason="attribute_match",
                    concept=concept_ref(child.sctid, child.pt),
                    parents=sorted(parents[child.sctid]),
                )

            # Child is confirmed by ontology inference and the agent
            self.logger.debug(
                f"Adding {child.sctid} {child.pt} as a new ancestor"
            )
            new_anchors.add(child.sctid)

        if not new_anchors:
            self.logger.debug("No new ancestors found")
            return False

        # Update the anchor set with the new one
        self.logger.debug(f"New ancestors: {new_anchors}")
        self.portrait.ancestor_anchors |= new_anchors
        return True


# https://stackoverflow.com/questions/28655198/best-way-to-display-logs-in-pyqt

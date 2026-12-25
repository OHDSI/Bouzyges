"""\
Prompt variants to compare. `baseline` is the production prompt. `legacy` is the
production subsumption prompt of the run in `results/first.jsonl`, frozen. Every
other variant adds rules to the question of `baseline`.

The winner reaches production by moving its method body into
`OpenAIPromptFormat`.
"""

from prompt import OpenAIPromptFormat, Prompt
from utils.types import BooleanAnswer, SCTDescription

# Frozen wording: do not edit, typos included, and do not build it from the
# production constants
LEGACY_SYSTEM = (
    "You are a domain expert system in clinical terminology who is helping to "
    "build a semantic representation of a concept in a clinical ontology by "
    "providing information about the concept's relationships to other concepts "
    "in the ontology.\n"
    "Your assignment is to provide information about the given term "
    "supertypes, attributes, attribute values, and other relevant information "
    "as requested, inferring them only from the term meaning and the provided "
    "context.\n"
    "Please note that in addition to providing accurate factually correct "
    "information, it is critically important that you provide answer in a "
    "format that is requested by the system, as answers will be parsed by a "
    "machine. Your answer should ALWAYS end with a line that says 'The answer "
    "is ' and the chosen option. This is the second time you are being asked "
    "the question, as the first time you failed to adhere to the format. "
    "Please make sure to follow the instructions..\n"
    "Your exact instructions are:\n"
    "Options that speculate about details not explicitly included in theterm "
    "meaning are to be avoided, e.g. term 'operation on abdominal region' "
    "should NOT be assumed to be a laparoscopic operation, as access method is "
    "not specified in the term. It absolutely required to explain your "
    "reasoning when providing answers. The automated system will look for the "
    "last answer surrounded by square brackets, e.g. [answer], so only one of "
    "the options should be selected and returned in this format. If the "
    "question looks like 'What is the topography of the pulmonary "
    "tuberculosis?', and the options are [Lung structure], [Heart structure], "
    "[Kidney structure], the good answer would end with[Lung structure].' "
    "Answers that do not include reasoning are unacceptable. Incorrect answers "
    "will be penalized: if a source term does contain a specific attribute, "
    "you must answer so."
)


class Legacy(OpenAIPromptFormat):
    """The subsumption prompt as it was before the rewrite."""

    def form_subsumption(
        self,
        term: str,
        prospective_supertype: SCTDescription,
        term_context: str | None = None,
        supertype_context: str | None = None,
    ) -> Prompt:
        prompt = [
            ("system", LEGACY_SYSTEM),
            (
                "user",
                (
                    f"Is the term '{term}' a subtype of the concept "
                    f"'{prospective_supertype}'?"
                ),
            ),
        ]
        if term_context:
            prompt.append(
                (
                    "user",
                    (
                        " Following information is provided about the term: "
                        + term_context
                    ),
                )
            )
        if supertype_context:
            prompt.append(
                (
                    "user",
                    (
                        " Following information is provided about the concept: "
                        + supertype_context
                    ),
                )
            )
        prompt.append(
            (
                "user",
                f"""Options are:
 - {BooleanAnswer.YES}: The term is a subtype of the concept.
 - {BooleanAnswer.NO}: The term is not a subtype of the concept.""",
            )
        )
        return self._finalise_prompt(
            prompt,
            frozenset((BooleanAnswer.YES, BooleanAnswer.NO)),
        )


class _AddedRule(OpenAIPromptFormat):
    """The production question followed by one or more rules."""

    RULE: str

    def subsumption_question(
        self, term: str, prospective_supertype: SCTDescription
    ) -> str:
        question = super().subsumption_question(term, prospective_supertype)
        return f"{question} {self.RULE}"


NO_INVENTED_SCOPE_RULE = (
    "Do not guess what a concept covers beyond what its name states."
)
WHOLE_NAME_RULE = (
    "Read the concept name as a whole: each qualifier in it limits what it "
    "covers, including every alternative joined by 'and' or 'or'."
)
OWN_MEANING_RULE = (
    "Decide from what the term and the concept mean, not from how you suppose "
    "an ontology files them."
)


class NoInventedScope(_AddedRule):
    """Forbid guessing what the concept covers."""

    RULE = NO_INVENTED_SCOPE_RULE


class WholeName(_AddedRule):
    """Keep the concept's qualifiers when reading each part of its name."""

    RULE = WHOLE_NAME_RULE


class OwnMeaning(_AddedRule):
    """Forbid arguing from a recalled or imagined hierarchy."""

    RULE = OWN_MEANING_RULE


class Combined(_AddedRule):
    """`whole-name` and `own-meaning` together."""

    RULE = f"{WHOLE_NAME_RULE} {OWN_MEANING_RULE}"


VARIANTS: dict[str, OpenAIPromptFormat] = {
    "baseline": OpenAIPromptFormat(),
    "legacy": Legacy(),
    "no-invented-scope": NoInventedScope(),
    "whole-name": WholeName(),
    "own-meaning": OwnMeaning(),
    "combined": Combined(),
}

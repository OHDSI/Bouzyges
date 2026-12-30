"""Prompt formats and the answer handling of Prompter; no model is called."""

import hashlib
import itertools
import json
import unittest

from bouzyges.parameters import PARAMS
from bouzyges.prompt import OpenAIPromptFormat, Prompt, VerbosePromptFormat
from bouzyges.prompter import Prompter
from bouzyges.utils.constants import NULL_ANSWER
from bouzyges.utils.exceptions import PrompterError
from bouzyges.utils.types import BooleanAnswer, EscapeHatch, SCTDescription

ESCAPE = EscapeHatch.WORD
OPTIONS = {1: SCTDescription("Beta"), 2: SCTDescription("Alpha")}


def text_of(prompt) -> str:
    if isinstance(prompt.prompt_message, str):
        return prompt.prompt_message
    return "\n".join(m["content"] for m in prompt.prompt_message)


def option_lines(prompt) -> list[str]:
    return [
        line.strip()
        for line in text_of(prompt).splitlines()
        if line.strip().startswith("- [")
    ]


class OptionContainers(unittest.TestCase):
    FORMATS = (VerbosePromptFormat, OpenAIPromptFormat)

    def containers(self):
        return {
            "dict values view": OPTIONS.values(),
            "tuple": tuple(OPTIONS.values()),
            "list": list(OPTIONS.values()),
            "set": set(OPTIONS.values()),
            "frozenset": frozenset(OPTIONS.values()),
        }

    def test_supertype_options_are_sorted_whatever_the_container(self):
        for fmt in self.FORMATS:
            for name, options in self.containers().items():
                with self.subTest(format=fmt.__name__, container=name):
                    prompt = fmt().form_supertype("term", options)
                    self.assertEqual(
                        option_lines(prompt)[:2], ["- [Alpha]", "- [Beta]"]
                    )
                    self.assertEqual(prompt.options, {"Alpha", "Beta"})

    def test_attribute_value_options_are_sorted_whatever_the_container(self):
        for fmt in self.FORMATS:
            for name, options in self.containers().items():
                with self.subTest(format=fmt.__name__, container=name):
                    prompt = fmt().form_attr_value("term", "Attr", options)
                    self.assertEqual(
                        option_lines(prompt)[:2], ["- [Alpha]", "- [Beta]"]
                    )
                    self.assertEqual(prompt.options, {"Alpha", "Beta"})

    def test_equal_prompts_for_equal_options_in_any_container(self):
        # Cache keys depend on it
        for fmt in self.FORMATS:
            self.assertEqual(
                fmt().form_supertype("t", OPTIONS.values()),
                fmt().form_supertype(
                    "t", tuple(reversed(list(OPTIONS.values())))
                ),
            )

    def test_option_context_is_attached_to_its_option(self):
        prompt = VerbosePromptFormat().form_supertype(
            "t", OPTIONS.values(), options_context={"Alpha": "first letter"}
        )
        self.assertIn("- [Alpha]: first letter", text_of(prompt))
        self.assertNotIn("[Beta]:", text_of(prompt))


class DefaultPrompts(unittest.TestCase):
    def test_default_prompts_keep_their_cache_keys(self):
        """\
Cached answers are found by the whole text of the messages: a change to a
default prompt, intended or not, asks every question anew.
"""
        fmt = OpenAIPromptFormat()
        options, ctx = ["Beta", "Alpha"], {"Beta": "second"}
        prompts = []
        for t, escape in itertools.product((None, "ctx"), (False, True)):
            prompts.append(
                fmt.form_supertype(
                    "term", options, escape, t, ctx if t else None
                )
            )
            prompts.append(
                fmt.form_attr_value(
                    "term", "Attr", options, t, t, ctx if t else None, escape
                )
            )
        for t, more in itertools.product((None, "ctx"), (None, "more")):
            prompts.append(fmt.form_attr_presence("term", "Attr", t, more))
            prompts.append(fmt.form_subsumption("term", "Super", t, more))
        text = json.dumps([p.to_json() for p in prompts], sort_keys=True)
        self.assertEqual(
            hashlib.sha256(text.encode()).hexdigest(),
            "d50dff6ed57171ba010c1a183357b198a539a6ecfd96f7728c72474e15324a41",
        )


class EscapeHatchInPrompts(unittest.TestCase):
    def test_supertype_offers_escape_only_when_allowed(self):
        for fmt in (VerbosePromptFormat, OpenAIPromptFormat):
            with self.subTest(format=fmt.__name__):
                allowed = fmt().form_supertype("t", OPTIONS.values(), True)
                refused = fmt().form_supertype("t", OPTIONS.values(), False)
                self.assertEqual(allowed.escape_hatch, ESCAPE)
                self.assertIn(
                    f"- {ESCAPE}: None of the above", text_of(allowed)
                )
                self.assertIsNone(refused.escape_hatch)
                self.assertNotIn("None of the above", text_of(refused))
        offered = VerbosePromptFormat().form_attr_value(
            "t", "A", OPTIONS.values()
        )
        self.assertEqual(offered.escape_hatch, EscapeHatch.WORD)
        self.assertIn("None of the above", text_of(offered))

    def test_openai_attribute_value_honours_allow_escape(self):
        fmt = OpenAIPromptFormat()
        refused = fmt.form_attr_value(
            "t", "A", OPTIONS.values(), allow_escape=False
        )
        allowed = fmt.form_attr_value(
            "t", "A", OPTIONS.values(), allow_escape=True
        )
        self.assertIsNone(refused.escape_hatch)
        self.assertNotIn("None of the above", text_of(refused))
        self.assertEqual(allowed.escape_hatch, ESCAPE)

    def test_verbose_attribute_value_honours_allow_escape(self):
        refused = VerbosePromptFormat().form_attr_value(
            "t", "A", OPTIONS.values(), allow_escape=False
        )
        self.assertIsNone(refused.escape_hatch)
        self.assertNotIn("None of the above", text_of(refused))

    def test_openai_supertype_without_options_is_refused(self):
        with self.assertRaises(ValueError):
            OpenAIPromptFormat().form_supertype("t", ())


class UnwrapClassAnswer(unittest.TestCase):
    unwrap = staticmethod(Prompter.unwrap_class_answer)

    def test_picks_the_single_option_mentioned(self):
        for options in (OPTIONS.values(), tuple(OPTIONS.values())):
            self.assertEqual(
                self.unwrap("It is clearly\n[Alpha]", options), "Alpha"
            )

    def test_last_mentioned_option_wins(self):
        self.assertEqual(
            self.unwrap("Not [Alpha] but [Beta]", OPTIONS.values()), "Beta"
        )

    def test_escape_hatch_is_recognised(self):
        self.assertIs(
            self.unwrap(f"None fit: {ESCAPE}", OPTIONS.values()), NULL_ANSWER
        )
        self.assertIsInstance(
            self.unwrap(f"{ESCAPE}", tuple(OPTIONS.values())), EscapeHatch
        )

    def test_escape_hatch_is_not_an_answer_when_not_allowed(self):
        with self.assertRaises(PrompterError):
            self.unwrap(f"{ESCAPE}", OPTIONS.values(), None)

    def test_unlisted_answer_is_an_error(self):
        with self.assertRaises(PrompterError):
            self.unwrap("[Gamma]", OPTIONS.values())

    def test_without_options_any_single_bracketed_text_is_the_answer(self):
        self.assertEqual(self.unwrap("so [Gamma]"), "Gamma")
        with self.assertRaises(PrompterError):
            self.unwrap("[one] and [two]")

    # Both spellings of "the agent chose nothing" must reach the worker as the
    # same kind of object
    def test_escape_hatch_has_one_representation(self):
        alone = self.unwrap(f"{ESCAPE}", OPTIONS.values())
        after_option = self.unwrap(
            f"[Alpha] is wrong, so {ESCAPE}", OPTIONS.values()
        )
        self.assertIsInstance(alone, EscapeHatch)
        self.assertIsInstance(after_option, EscapeHatch)
        self.assertIs(alone, NULL_ANSWER)
        self.assertIs(after_option, NULL_ANSWER)


class UnwrapBoolAnswer(unittest.TestCase):
    def test_yes_and_no(self):
        self.assertTrue(
            Prompter.unwrap_bool_answer(f"Sure {BooleanAnswer.YES}")
        )
        self.assertFalse(Prompter.unwrap_bool_answer(f"{BooleanAnswer.NO}"))

    def test_both_or_neither_is_an_error(self):
        for answer in (f"{BooleanAnswer.YES} {BooleanAnswer.NO}", "maybe"):
            with self.assertRaises(PrompterError):
                Prompter.unwrap_bool_answer(answer)

    def test_final_line_wins_over_the_reasoning(self):
        yes, no = BooleanAnswer.YES, BooleanAnswer.NO
        for reasoning, verdict, expected in (
            (f"It might be {yes}, but it is only usual.", no, False),
            (f"One could say {no}. Every case qualifies.", yes, True),
            (f"Options are {yes} and {no}.", yes, True),
        ):
            with self.subTest(reasoning):
                answer = f"{reasoning}\nThe answer is {verdict}\n\n"
                self.assertIs(Prompter.unwrap_bool_answer(answer), expected)

    def test_verdict_before_the_last_line_is_still_found(self):
        answer = f"The answer is {BooleanAnswer.NO}\nHope this helps."
        self.assertFalse(Prompter.unwrap_bool_answer(answer))

    def test_ambiguous_last_line_is_an_error(self):
        answer = f"Reasoning.\n{BooleanAnswer.YES} or {BooleanAnswer.NO}"
        for text in (answer, ""):
            with self.assertRaises(PrompterError):
                Prompter.unwrap_bool_answer(text)

    def test_boolean_answer_constants(self):
        self.assertEqual(BooleanAnswer(True), BooleanAnswer.YES)
        self.assertEqual(BooleanAnswer(False), BooleanAnswer.NO)


class ScriptedPrompter(Prompter):
    """Answers from a script; records what it was asked."""

    _model_id = "scripted"
    min_attempts = 3

    def __init__(self, script):
        super().__init__(
            PARAMS.api.model_copy(update={"cache_db": None}),
            prompt_format=VerbosePromptFormat(),
        )
        self.script = list(script)
        self.asked = []

    async def _prompt_bool_answer(self, prompt, record_attempt):
        self.asked.append((prompt, record_attempt))
        return self.script.pop(0)

    async def _prompt_class_answer(
        self, allow_escape, options, prompt, record_attempt
    ):
        self.asked.append((prompt, record_attempt))
        return self.unwrap_class_answer(
            self.script.pop(0), options, ESCAPE if allow_escape else None
        )

    def report_usage(self):
        pass


class TestPrompterFlow(unittest.IsolatedAsyncioTestCase):
    async def test_majority_vote_stops_at_enough_equal_answers(self):
        prompter = ScriptedPrompter([True, False, False, True])
        self.assertFalse(await prompter.prompt_attr_presence("t", "A"))
        # min_attempts=3 means two equal answers win
        self.assertEqual([a for _, a in prompter.asked], [1, 2, 3])
        self.assertEqual(prompter.script, [True])

    async def test_agreement_needs_only_two_attempts(self):
        prompter = ScriptedPrompter([True, True, False])
        self.assertTrue(await prompter.prompt_subsumption("t", "Super"))
        self.assertEqual(len(prompter.asked), 2)

    async def test_supertype_from_dict_values(self):
        prompter = ScriptedPrompter(["[Alpha]", "[Alpha]"])
        got = await prompter.prompt_supertype("t", OPTIONS.values())
        self.assertEqual(got, "Alpha")
        self.assertEqual(prompter.asked[0][0].options, {"Alpha", "Beta"})

    async def test_supertype_from_tuple_with_escape(self):
        prompter = ScriptedPrompter([f"{ESCAPE}", f"{ESCAPE}"])
        got = await prompter.prompt_supertype("t", tuple(OPTIONS.values()))
        self.assertIsInstance(got, EscapeHatch)

    async def test_attribute_value_from_dict_values_without_escape(self):
        prompter = ScriptedPrompter(["[Beta]", "[Beta]"])
        got = await prompter.prompt_attr_value(
            "t", "Attr", OPTIONS.values(), allow_escape=False
        )
        self.assertEqual(got, "Beta")

    async def test_no_cache_is_configured(self):
        prompter = ScriptedPrompter([])
        self.assertIsNone(prompter.cache)
        self.assertIsNone(prompter.cache_get(None, 1))  # type: ignore[arg-type]


class SystemMessagePerTask(unittest.TestCase):
    def test_each_task_gets_only_what_applies(self):
        for fmt in (VerbosePromptFormat(), OpenAIPromptFormat()):
            choice, escape = fmt.CHOICE_INSTRUCTIONS, fmt.ESCAPE_INSTRUCTIONS
            for name, prompt, has_choice, has_escape in (
                ("presence", fmt.form_attr_presence("t", "A"), False, False),
                ("subsumption", fmt.form_subsumption("t", "C"), False, False),
                ("supertype", fmt.form_supertype("t", ["C"]), True, True),
                (
                    "value",
                    fmt.form_attr_value("t", "A", ["C"], allow_escape=False),
                    True,
                    False,
                ),
            ):
                with self.subTest(format=type(fmt).__name__, task=name):
                    text = text_of(prompt)
                    self.assertIn(fmt.INSTRUCTIONS, text)
                    self.assertEqual(choice in text, has_choice)
                    self.assertEqual(escape in text, has_escape)


class AttributeDefinitionLabel(unittest.TestCase):
    DEFINITION = "Frobnication is how a widget got bent."

    def prompts(self, fmt, context):
        yield fmt.form_attr_presence(
            "term", "attribute", attribute_context=context
        )
        yield fmt.form_attr_value(
            "term", "attribute", OPTIONS.values(), attribute_context=context
        )

    def test_definition_is_labelled_as_background(self):
        for fmt in (VerbosePromptFormat(), OpenAIPromptFormat()):
            labelled = fmt.ATTRIBUTE_BACKGROUND + self.DEFINITION
            for prompt in self.prompts(fmt, self.DEFINITION):
                with self.subTest(fmt=type(fmt).__name__):
                    self.assertIn(labelled, text_of(prompt))
            for prompt in self.prompts(fmt, None):
                self.assertNotIn("Background only", text_of(prompt))


class OpenAISystemMessage(unittest.TestCase):
    def test_only_the_first_message_is_a_system_one(self):
        prompt = OpenAIPromptFormat().form_attr_presence("term", "attribute")
        roles = [message["role"] for message in prompt.prompt_message]
        self.assertEqual(roles[0], "system")
        self.assertNotIn("system", roles[1:])


class OpenAIPrompterConstruction(unittest.IsolatedAsyncioTestCase):
    async def test_passes_api_parameters_to_base_prompter(self):
        import os
        from unittest import mock

        import httpx2

        from bouzyges.prompter.openai import OpenAIPrompter

        api = PARAMS.api.model_copy(update={"cache_db": None})
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}):
            async with httpx2.AsyncClient() as client:
                prompter = OpenAIPrompter(
                    prompt_format=OpenAIPromptFormat(),
                    api_parameters=api,
                    http_client=client,
                    model="test-model",
                )
        self.assertEqual(prompter._model_id, "test-model")

    async def test_client_uses_configured_endpoint(self):
        import os
        from unittest import mock

        import httpx2

        from bouzyges.prompter.openai import OpenAIPrompter

        api = PARAMS.api.model_copy(
            update={
                "cache_db": None,
                "openai_endpoint": "http://localhost:1234/v1",
            }
        )
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}):
            async with httpx2.AsyncClient() as client:
                prompter = OpenAIPrompter(
                    prompt_format=OpenAIPromptFormat(),
                    api_parameters=api,
                    http_client=client,
                    model="test-model",
                )
        self.assertEqual(
            str(prompter._client.base_url), "http://localhost:1234/v1/"
        )


class OpenAIRetryPolicy(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def rate_limit_error(code: str):
        import httpx2
        import openai

        response = httpx2.Response(
            429, request=httpx2.Request("POST", "http://openai.test/")
        )
        return openai.RateLimitError(
            "429", response=response, body={"code": code, "message": "429"}
        )

    async def make_prompter(self, *outcomes):
        import os
        from unittest import mock

        import httpx2
        import tenacity

        from bouzyges.prompter.openai import OpenAIPrompter

        api = PARAMS.api.model_copy(update={"cache_db": None})
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}):
            client = httpx2.AsyncClient()
            self.addAsyncCleanup(client.aclose)
            prompter = OpenAIPrompter(
                prompt_format=OpenAIPromptFormat(),
                api_parameters=api,
                http_client=client,
                model="test-model",
            )
        create = mock.AsyncMock(side_effect=outcomes)
        prompter._client = mock.Mock(
            chat=mock.Mock(completions=mock.Mock(create=create))
        )
        patcher = mock.patch.object(
            OpenAIPrompter._get_completion.retry,
            "wait",
            tenacity.wait_none(),
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        return prompter, create

    async def test_answer_without_text_is_asked_again(self):
        from unittest import mock

        def completion(content):
            message = mock.Mock(content=content)
            return mock.Mock(choices=[mock.Mock(message=message)], usage=None)

        prompter, create = await self.make_prompter(
            completion(None), completion("The answer is [AYE]")
        )
        prompt = prompter.prompt_format.form_attr_presence(
            "Pelvic hernia", "Due to"
        )

        self.assertTrue(
            await prompter._prompt_answer(prompt, prompter._read_bool_answer, 1)
        )
        self.assertEqual(create.await_count, 2)

    async def test_configured_timeout_is_sent(self):
        prompter, create = await self.make_prompter("done", "done")
        for configured, sent in ((120, 120), (0, None)):
            prompter._request_timeout = configured
            await prompter._get_completion(messages=[])
            self.assertEqual(create.call_args.kwargs["timeout"], sent)

    @staticmethod
    def timeout_error(cause: str = "ReadTimeout"):
        import httpx2
        import openai

        request = httpx2.Request("POST", "http://openai.test/")
        error = openai.APITimeoutError(request=request)
        error.__cause__ = getattr(httpx2, cause)("slow", request=request)
        return error

    def sent_timeouts(self, create) -> list:
        return [call.kwargs["timeout"] for call in create.call_args_list]

    async def test_slow_answers_are_given_longer_each_time(self):
        prompter, create = await self.make_prompter(
            *[self.timeout_error() for _ in range(5)], "done", "done"
        )
        prompter._request_timeout = 15
        self.assertEqual(await prompter._get_completion(messages=[]), "done")
        self.assertEqual(
            self.sent_timeouts(create), [15, 30, 60, 120, 240, 480]
        )
        # The next question starts from what was enough
        await prompter._get_completion(messages=[])
        self.assertEqual(self.sent_timeouts(create)[-1], 480)

    async def test_answer_that_never_comes_is_given_up(self):
        import openai

        prompter, create = await self.make_prompter(
            *[self.timeout_error() for _ in range(20)]
        )
        prompter._request_timeout = 100
        with self.assertRaises(openai.APITimeoutError):
            await prompter._get_completion(messages=[])
        self.assertEqual(
            self.sent_timeouts(create), [100, 200, 400, 600, 600, 600]
        )

    async def test_unreachable_server_is_not_given_longer(self):
        prompter, create = await self.make_prompter(
            self.timeout_error("ConnectTimeout"), "done"
        )
        prompter._request_timeout = 15
        await prompter._get_completion(messages=[])
        self.assertEqual(self.sent_timeouts(create), [15, 15])

    async def test_out_of_credit_fails_without_retrying(self):
        import openai

        error = self.rate_limit_error("insufficient_quota")
        prompter, create = await self.make_prompter(error, error, error)
        with self.assertRaises(openai.RateLimitError):
            await prompter._get_completion(messages=[])
        self.assertEqual(create.await_count, 1)

    async def test_throttling_is_retried(self):
        error = self.rate_limit_error("rate_limit_exceeded")
        prompter, create = await self.make_prompter(error, error, "done")
        self.assertEqual(await prompter._get_completion(messages=[]), "done")
        self.assertEqual(create.await_count, 3)

    async def test_out_of_credit_surfaces_as_prompter_error(self):
        from bouzyges.utils.exceptions import PrompterError

        error = self.rate_limit_error("insufficient_quota")
        prompter, create = await self.make_prompter(error)
        with self.assertRaisesRegex(PrompterError, "Failed to get a response"):
            await prompter._prompt_answer(Prompt("ask"), str, 1)
        self.assertEqual(create.await_count, 1)


if __name__ == "__main__":
    unittest.main()

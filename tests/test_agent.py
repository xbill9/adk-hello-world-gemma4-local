"""Offline tests of agent.py: the empty-turn retry and the tool list (no model, no server)."""

import asyncio
import importlib
import os
import sys
import unittest
from unittest import mock

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "agents")
)
from google.adk.models.lite_llm import LiteLlm  # noqa: E402
from google.adk.models.llm_response import LlmResponse  # noqa: E402
from google.genai import types  # noqa: E402

from hello_gemma import agent as A  # noqa: E402


def response(*parts):
    return LlmResponse(content=types.Content(role="model", parts=list(parts)))


EMPTY = [LlmResponse()]
NO_PARTS = [response()]
TEXT = [response(types.Part(text="It is 9:00 in Tokyo."))]
BLANK_TEXT = [response(types.Part(text="  \n"))]
TOOL = [
    response(
        types.Part(
            function_call=types.FunctionCall(
                name="get_current_time", args={"city": "Tokyo"}
            )
        )
    )
]


def run(turns, retry="1"):
    """Drive RetryEmptyLiteLlm against a stand-in LiteLlm that plays one scripted turn per call."""
    calls = []

    async def generate(self, llm_request, stream=False):
        calls.append(1)
        for r in turns[len(calls) - 1]:
            yield r

    model = A.RetryEmptyLiteLlm(
        model="openai/gemma-4-e2b", api_base="http://127.0.0.1:9/v1", api_key="local"
    )

    async def collect():
        return [r async for r in model.generate_content_async(None)]

    with (
        mock.patch.object(LiteLlm, "generate_content_async", generate),
        mock.patch.dict(os.environ, {"GEMMA_RETRY_EMPTY": retry}),
    ):
        return asyncio.run(collect()), len(calls)


class Retry(unittest.TestCase):
    def test_text_on_first_try_is_passed_through(self):
        self.assertEqual(run([TEXT]), (TEXT, 1))

    def test_tool_call_counts_as_a_reply(self):
        self.assertEqual(run([TOOL]), (TOOL, 1))

    def test_empty_turn_is_asked_again(self):
        self.assertEqual(run([EMPTY, TEXT]), (TEXT, 2))

    def test_content_without_parts_is_empty(self):
        self.assertEqual(run([NO_PARTS, TOOL]), (TOOL, 2))

    def test_whitespace_only_text_is_empty(self):
        self.assertEqual(run([BLANK_TEXT, TEXT]), (TEXT, 2))

    def test_three_empty_turns_return_the_last(self):
        self.assertEqual(run([EMPTY, EMPTY, EMPTY]), (EMPTY, 3))

    def test_retry_off_asks_once(self):
        self.assertEqual(run([EMPTY, TEXT], retry="0"), (EMPTY, 1))


class Tools(unittest.TestCase):
    def names(self, diff):
        """The tool list is fixed at import, so reload the module under the setting."""
        with mock.patch.dict(os.environ, {"GEMMA_DIFF_TOOL": diff}):
            names = sorted(f.__name__ for f in importlib.reload(A).root_agent.tools)
        importlib.reload(A)
        return names

    def test_difference_tool_on_by_default(self):
        self.assertEqual(
            self.names("1"),
            ["get_current_time", "get_time_difference", "get_weather"],
        )

    def test_difference_tool_off(self):
        self.assertEqual(self.names("0"), ["get_current_time", "get_weather"])


if __name__ == "__main__":
    unittest.main()

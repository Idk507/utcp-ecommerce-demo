from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from nebius_utcp.llm_client import NebiusLLMClient


class GenerateToolResultResponseTests(TestCase):
    def test_empty_response_preserves_runtime_error(self) -> None:
        client = object.__new__(NebiusLLMClient)
        client.client = Mock()
        client.model = "test-model"
        client.client.chat.completions.create.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=None, tool_calls=None),
                    finish_reason="stop",
                )
            ]
        )

        with self.assertRaisesRegex(RuntimeError, "empty final response"):
            client.generate_tool_result_response(
                assistant_message=SimpleNamespace(
                    content=None,
                    tool_calls=[],
                ),
                tool_results=[
                    {
                        "tool_call_id": "call-1",
                        "content": '{"result": "sample"}',
                    }
                ],
            )

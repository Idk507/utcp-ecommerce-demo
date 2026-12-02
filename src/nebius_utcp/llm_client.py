
"""Nebius Token Factory client for text generation and tool orchestration."""

import logging
from typing import Any

from openai import (
    OpenAI,
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
)

from nebius_utcp.config import get_settings


logger = logging.getLogger(__name__)


class NebiusLLMClient:
    """Client for Nebius Token Factory's OpenAI-compatible API."""

    def __init__(self) -> None:
        """Initialize the client using the application configuration."""

        settings = get_settings()

        self.model = settings.model

        self.client = OpenAI(
            api_key=settings.api_key,
            base_url=settings.base_url,
            timeout=60.0,
            max_retries=2,
        )

        logger.info(
            "Nebius client initialized. Model: %s",
            self.model,
        )

    def generate(self, prompt: str) -> str:
        """Generate a regular text response from Nebius."""

        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a helpful AI engineering assistant."
                        ),
                    },
                    {
                        "role": "user",
                        "content": prompt,
                    },
                ],
                temperature=0,
                max_tokens=1500,
            )

            answer = response.choices[0].message.content or ""

            logger.info(
                "Text generation completed. Model: %s",
                self.model,
            )

            return answer

        except AuthenticationError:
            logger.exception("Nebius authentication failed.")
            raise

        except APIStatusError:
            logger.exception("Nebius API returned an error.")
            raise

        except (APIConnectionError, APITimeoutError):
            logger.exception("Nebius connection or timeout failed.")
            raise

    def request_tool_call(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ):
        """Request the next assistant response in a tool-calling cycle.

        Args:
            messages: Complete conversation history. This includes
                system, user, assistant and tool messages.
            tools: OpenAI-compatible function definitions generated
                from the registered UTCP tools.

        Returns:
            The assistant message, which may contain tool calls or
            a final natural-language response.

        Raises:
            ValueError: If messages or tools are empty.
            RuntimeError: If Nebius returns an invalid response.
        """

        if not messages:
            raise ValueError("Conversation messages cannot be empty.")

        if not tools:
            raise ValueError("At least one tool must be provided.")

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools,
                tool_choice="auto",
                temperature=0,
                max_tokens=2048,
            )

            if not response.choices:
                raise RuntimeError(
                    "Nebius returned no completion choices."
                )

            assistant_message = response.choices[0].message

            logger.info(
                "Nebius orchestration request completed. "
                "Tool calls: %d",
                len(assistant_message.tool_calls or []),
            )

            return assistant_message

        except AuthenticationError:
            logger.exception("Nebius authentication failed.")
            raise

        except APIStatusError:
            logger.exception("Nebius API returned an error.")
            raise

        except (APIConnectionError, APITimeoutError):
            logger.exception("Nebius connection or timeout failed.")
            raise

    def generate_tool_result_response(
        self,
        assistant_message: Any,
        tool_results: list[dict[str, str]],
    ) -> str:
        """Generate a final response using previously executed tool results.

        Retained for compatibility with the earlier single-round
        orchestration implementation. The current multi-step agent
        generates its final response directly through request_tool_call().
        """

        if not tool_results:
            raise ValueError("Tool results cannot be empty.")

        messages = [
            {
                "role": "system",
                "content": (
                    "Answer using only the actual tool results. "
                    "Do not invent information. "
                    "Do not request additional tools. "
                    "Provide a complete final answer."
                ),
            },
            {
                "role": "assistant",
                "content": assistant_message.content,
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.function.name,
                            "arguments": call.function.arguments,
                        },
                    }
                    for call in assistant_message.tool_calls
                ],
            },
        ]

        for result in tool_results:
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": result["tool_call_id"],
                    "content": result["content"],
                }
            )

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0,
                max_tokens=2000,
            )

            if not response.choices:
                raise RuntimeError(
                    "Nebius returned no final completion choices."
                )

            answer = response.choices[0].message.content

            if not answer or not answer.strip():
                raise RuntimeError(
                    "Nebius returned an empty final response."
                )

            return answer.strip()

        except AuthenticationError:
            logger.exception("Nebius authentication failed.")
            raise

        except APIStatusError:
            logger.exception("Nebius API returned an error.")
            raise

        except (APIConnectionError, APITimeoutError):
            logger.exception("Nebius connection or timeout failed.")
            raise

    def close(self) -> None:
        """Release the underlying HTTP client resources."""

        self.client.close()

        logger.info("Nebius client closed.")

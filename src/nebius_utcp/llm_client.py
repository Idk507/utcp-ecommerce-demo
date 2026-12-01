
"""Nebius LLM client using the OpenAI-compatible API."""

import logging
import json

from nebius_utcp.tool_schemas import INVENTORY_TOOLS

from openai import (
    OpenAI,
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
)

from nebius_utcp.config import get_settings


logger = logging.getLogger(__name__)


class NebiusLLMClient:
    """Client responsible for interacting with Nebius Token Factory."""

    def __init__(self) -> None:
        """Initialize the Nebius client using application settings."""

        settings = get_settings()

        self.model = settings.model

        self.client = OpenAI(
            api_key=settings.api_key,
            base_url=settings.base_url,
            timeout=60.0,
            max_retries=2,
        )

    def generate(self, prompt: str) -> str:
        """Generate a response from the configured Nebius model."""

        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful AI engineering assistant.",
                    },
                    {
                        "role": "user",
                        "content": prompt,
                    },
                ],
            )

            message = response.choices[0].message

            logger.info(
                "LLM request completed. Model: %s",
                self.model,
            )

            return message.content or ""

        except APIStatusError:
            logger.exception("Nebius API returned an error.")
            raise

        except (APIConnectionError, APITimeoutError):
            logger.exception("Unable to connect to Nebius.")
            raise

    def close(self) -> None:
        """Release the underlying HTTP client resources."""

        self.client.close()

    def request_tool_call(self, user_message: str, tools: list[dict]):
        """Ask Nemotron to respond using the supplied function definitions.

        Args:
            user_message: The user's natural-language request.
            tools: OpenAI-compatible function tool schemas.

        Returns:
            The assistant message returned by the model.

        Raises:
            RuntimeError: If the model request fails.
        """
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are an inventory assistant. "
                            "Use the get_inventory function when the user "
                            "asks about product availability. "
                            "Do not invent inventory quantities."
                        ),
                    },
                    {
                        "role": "user",
                        "content": user_message,
                    },
                ],
                tools=tools,
                tool_choice="auto",
                temperature=0,
                max_tokens=512,
            )

            return response.choices[0].message

        except Exception as exc:
            # Avoid exposing credentials or internal request details.
            raise RuntimeError(
                "Failed to request a tool call from Nebius."
            ) from exc


def main() -> None:
    """Run a basic interactive-independent connectivity demonstration."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    llm = NebiusLLMClient()

    try:
        response = llm.generate(
            "Explain what an API is in two simple sentences."
        )

        print("\nNemotron response:")
        print(response)

        # Ask Nemotron to identify the appropriate function call.
        message = llm.request_tool_call(
            user_message="How many laptops are available?",
            tools=INVENTORY_TOOLS,
        )

        print("\nModel response:")

        # Check whether the model requested a function call.
        if message.tool_calls:
            for tool_call in message.tool_calls:
                function_name = tool_call.function.name
                arguments = json.loads(tool_call.function.arguments or "{}")

                print(f"Function selected: {function_name}")
                print(f"Arguments generated: {arguments}")

        else:
            print(f"Model answered directly: {message.content}")


    finally:
        llm.close()


if __name__ == "__main__":
    main()

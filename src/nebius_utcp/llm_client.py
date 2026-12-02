
"""Nebius LLM client using the OpenAI-compatible API."""

import logging
import json

from nebius_utcp.tool_schema import INVENTORY_TOOLS

from openai import (
    OpenAI,
    AuthenticationError,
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

    
    def request_tool_call(
        self,
        user_message: str,
        tools: list[dict],
    ):
        """Ask the model to select an available tool."""

        if not user_message or not user_message.strip():
            raise ValueError("User message cannot be empty.")

        if not tools:
            raise ValueError("At least one tool must be provided.")

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are an AI assistant with access to external "
                            "tools. Select an appropriate tool when required. "
                            "Never invent tool names, arguments, or API results. "
                            "Only use the tools provided in the request."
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
                max_tokens=1024,
            )

            return response.choices[0].message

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
        assistant_message,
        tool_results: list[dict],
    ) -> str:
        """Generate a final answer grounded in executed UTCP tool results.

        The model receives the original assistant tool-call message and
        corresponding tool responses. It must summarize those results
        instead of initiating another tool call.
        """

        if not tool_results:
            raise ValueError("Tool results cannot be empty.")

        messages = [
            {
                "role": "system",
                "content": (
                    "You are an AI research assistant. "
                    "You have received the results of external API calls. "
                    "Your task is to produce the final answer using only "
                    "the information contained in those results. "
                    "Do not request additional tools. "
                    "Do not say that you will search, investigate, or "
                    "broaden the search. "
                    "Do not invent missing information. "
                    "If information is unavailable, explicitly say so. "
                    "Present the results clearly with titles, authors, "
                    "publication years, and relevant identifiers where "
                    "available. "
                    "Finish the task in this response."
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

            final_message = response.choices[0].message

            # A final-answer request should not initiate another tool cycle.
            if getattr(final_message, "tool_calls", None):
                raise RuntimeError(
                    "The model attempted another tool call instead of "
                    "generating the final answer."
                )

            answer = final_message.content

            if not answer or not answer.strip():
                raise RuntimeError(
                    "Nebius returned an empty final response."
                )

            logger.info(
                "Final response generated successfully. Model: %s",
                self.model,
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

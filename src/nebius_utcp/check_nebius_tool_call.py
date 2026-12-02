
"""Verify OpenAI-compatible function calling with Nebius DeepSeek."""

import json
import logging

from nebius_utcp.llm_client import NebiusLLMClient


logger = logging.getLogger(__name__)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_books",
            "description": (
                "Search for books using a title, author, or subject."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The book search query.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of results.",
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    }
]


def main() -> None:
    """Test whether the configured model returns a function call."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(name)s: %(message)s",
    )

    client = NebiusLLMClient()

    try:
        message = client.request_tool_call(
            user_message=(
                "Find books about retrieval augmented generation. "
                "Use the search_books function."
            ),
            tools=TOOLS,
        )

        if not message.tool_calls:
            print("The model did not return a function call.")
            print("Model response:", message.content)
            return

        print("Function calling is working.")

        for tool_call in message.tool_calls:
            arguments = json.loads(
                tool_call.function.arguments or "{}"
            )

            print("\nFunction name:", tool_call.function.name)
            print("Arguments:", json.dumps(arguments, indent=2))
            print("Tool call ID:", tool_call.id)

    except Exception:
        logger.exception("Function-calling verification failed.")
        raise

    finally:
        client.close()


if __name__ == "__main__":
    main()

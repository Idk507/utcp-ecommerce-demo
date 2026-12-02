
"""End-to-end Nebius + UTCP agent using the Open Library API.

Flow:
    1. Register the Open Library OpenAPI document with UTCP.
    2. Discover the available tools.
    3. Expose an explicit allowlist of read-only tools to Nebius.
    4. Let the LLM select a tool and generate its arguments.
    5. Execute the selected tool through UTCP.
    6. Send the real tool results back to the LLM.
    7. Return a natural-language response.

Run from the project root:
    $env:PYTHONPATH = "src"
    python -m nebius_utcp.agent
"""

import asyncio
import json
import logging
import re
from typing import Any

from utcp.utcp_client import UtcpClient
from utcp_http.http_call_template import HttpCallTemplate

from nebius_utcp.llm_client import NebiusLLMClient


logger = logging.getLogger(__name__)

# Open Library's verified OpenAPI document.
OPENLIBRARY_OPENAPI_URL = "https://openlibrary.org/openapi.json"

# Explicit allowlist: only expose read-oriented search operations.
# Do not expose every discovered endpoint to the LLM.
ALLOWED_TOOL_NAMES = {
    "openlibrary.search_json_search_json_get",
    "openlibrary.search_subjects_json_search_subjects_json_get",
    "openlibrary.search_authors_json_search_authors_json_get",
    "openlibrary.search_editions_json_search_editions_json_get",
}

# Maximum number of consecutive tool-execution rounds.
MAX_TOOL_ROUNDS = 5

# Maximum number of parallel tool calls accepted in one model response.
MAX_TOOL_CALLS_PER_ROUND = 4

# Maximum amount of data passed back to the model per tool call.
MAX_TOOL_RESULT_CHARS = 12000



TOOL_DESCRIPTIONS = {
    "openlibrary.search_json_search_json_get": (
        "Search the Open Library book catalogue. Use this tool to find "
        "books by topic, title, author, or keywords. Supply the search "
        "query using the parameters defined in the tool schema."
    ),
    "openlibrary.search_subjects_json_search_subjects_json_get": (
        "Search Open Library subject categories. Use this to discover "
        "books and catalogue subjects related to a topic."
    ),
    "openlibrary.search_authors_json_search_authors_json_get": (
        "Search Open Library authors by name."
    ),
    "openlibrary.search_editions_json_search_editions_json_get": (
        "Search Open Library book editions and publication information."
    ),
}


class NebiusUTCPAgent:
    """Orchestrate Nebius function calling and UTCP tool execution."""

    def __init__(self) -> None:
        """Initialize the LLM client and empty UTCP state."""

        self.llm_client = NebiusLLMClient()
        self.utcp_client: UtcpClient | None = None

        # Original UTCP tool objects indexed by their fully qualified names.
        self.registered_tools: dict[str, Any] = {}

        # Maps model-facing function names to original UTCP tool names.
        self.tool_name_mapping: dict[str, str] = {}

    async def initialize(self) -> None:
        """Create the UTCP client and register the Open Library manual."""

        if self.utcp_client is not None:
            return

        self.utcp_client = await UtcpClient.create()

        manual_template = HttpCallTemplate(
            name="openlibrary",
            call_template_type="http",
            url=OPENLIBRARY_OPENAPI_URL,
            http_method="GET",
            content_type="application/json",
        )

        try:
            registration = await self.utcp_client.register_manual(
                manual_template
            )

            if not registration.success:
                errors = getattr(registration, "errors", None)
                raise RuntimeError(
                    f"Open Library manual registration failed: {errors}"
                )

            manual = registration.manual
            discovered_tools = getattr(manual, "tools", None) or []

            if not discovered_tools:
                raise RuntimeError(
                    "UTCP registered the manual but discovered no tools."
                )

            # Clear previous state in case initialization is retried.
            self.registered_tools.clear()
            self.tool_name_mapping.clear()

            print("\nDISCOVERED OPEN LIBRARY TOOLS")
            print("=" * 70)

            for tool in discovered_tools:
                tool_name = getattr(tool, "name", None)

                if not tool_name:
                    continue

                print(tool_name)

                if tool_name in ALLOWED_TOOL_NAMES:
                    self.registered_tools[tool_name] = tool

            if not self.registered_tools:
                raise RuntimeError(
                    "None of the allowlisted Open Library tools were "
                    "discovered. Check the discovered tool names above."
                )

            print("\nTOOLS APPROVED FOR THE LLM")
            print("=" * 70)

            for tool_name in self.registered_tools:
                print(tool_name)

            logger.info(
                "Open Library registration completed. Approved tools: %d",
                len(self.registered_tools),
            )

        except Exception:
            logger.exception("Failed to initialize the UTCP client.")
            await self.close()
            raise

    @staticmethod
    def _serialize_input_schema(tool: Any) -> dict[str, Any]:
        """Convert a UTCP input schema into an OpenAI-compatible schema.

        UTCP input schemas may be Pydantic models. Some schemas contain
        properties but omit the root-level type. In that case, the root
        type is inferred as object.
        """

        inputs = getattr(tool, "inputs", None)

        if inputs is None:
            raise ValueError(
                f"Tool {getattr(tool, 'name', '<unknown>')} has no input schema."
            )

        if hasattr(inputs, "model_dump"):
            schema = inputs.model_dump(
                mode="json",
                by_alias=True,
                exclude_none=True,
            )
        elif hasattr(inputs, "dict"):
            schema = inputs.dict(
                by_alias=True,
                exclude_none=True,
            )
        elif isinstance(inputs, dict):
            schema = inputs.copy()
        else:
            raise TypeError(
                f"Unsupported input schema type: {type(inputs).__name__}"
            )

        if not isinstance(schema, dict):
            raise TypeError("The serialized input schema must be a dictionary.")

        # The LLM function interface expects an object at the root.
        schema.pop("$schema", None)

        if "properties" in schema and schema.get("type") is None:
            schema["type"] = "object"

        if schema.get("type") is None:
            raise ValueError(
                f"Cannot infer root schema type for "
                f"{getattr(tool, 'name', '<unknown>')}: {schema}"
            )

        if schema["type"] != "object":
            raise ValueError(
                f"Tool input schema must be an object, received "
                f"{schema['type']!r} for "
                f"{getattr(tool, 'name', '<unknown>')}."
            )

        schema.setdefault("properties", {})
        schema.setdefault("additionalProperties", False)

        # Keep the original required list only if it exists.
        # Do not invent required parameters.
        if "required" in schema and not isinstance(schema["required"], list):
            raise ValueError("Schema 'required' must be a list.")

        return schema

    @staticmethod
    def _to_llm_function_name(utcp_tool_name: str) -> str:
        """Convert a namespaced UTCP tool name into a valid function name."""

        normalized = re.sub(
            r"[^a-zA-Z0-9_-]",
            "_",
            utcp_tool_name,
        )

        # OpenAI-compatible function names have a 64-character limit.
        if len(normalized) > 64:
            raise ValueError(
                f"Function name exceeds 64 characters: {normalized}"
            )

        return normalized

    def build_llm_tools(self) -> list[dict[str, Any]]:
        """Build function definitions from the approved UTCP tools."""

        llm_tools: list[dict[str, Any]] = []

        self.tool_name_mapping.clear()

        for utcp_name, tool in self.registered_tools.items():
            function_name = self._to_llm_function_name(utcp_name)
            input_schema = self._serialize_input_schema(tool)

            description = TOOL_DESCRIPTIONS.get(
                utcp_name,
                getattr(tool, "description", None)
                or "Execute the corresponding Open Library operation.",
            )

            llm_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": function_name,
                        "description": description,
                        "parameters": input_schema,
                    },
                }
            )

            self.tool_name_mapping[function_name] = utcp_name

            logger.info(
                "Prepared LLM function: %s -> %s",
                function_name,
                utcp_name,
            )

            print(f"\nLLM FUNCTION: {function_name}")
            print(
                json.dumps(
                    input_schema,
                    indent=2,
                    ensure_ascii=False,
                )
            )

        if not llm_tools:
            raise RuntimeError("No valid tools were prepared for Nebius.")

        return llm_tools

    @staticmethod
    def _parse_tool_arguments(arguments: str) -> dict[str, Any]:
        """Parse and validate JSON arguments generated by the LLM."""

        try:
            parsed = json.loads(arguments)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"The LLM returned invalid JSON tool arguments: {exc}"
            ) from exc

        if not isinstance(parsed, dict):
            raise ValueError("Tool arguments must be a JSON object.")

        return parsed

    @staticmethod
    def _serialize_tool_result(result: Any) -> str:
        """Convert a UTCP result into a safe string for the LLM."""

        try:
            return json.dumps(
                result,
                ensure_ascii=False,
                default=str,
            )
        except (TypeError, ValueError):
            return str(result)

    async def execute_tool_calls(
        self,
        assistant_message: Any,
    ) -> list[dict[str, str]]:
        """Execute all tool calls returned by the model through UTCP."""

        if self.utcp_client is None:
            raise RuntimeError("UTCP client has not been initialized.")

        tool_calls = getattr(assistant_message, "tool_calls", None) or []

        if not tool_calls:
            return []

        tool_results: list[dict[str, str]] = []

        for tool_call in tool_calls:
            call_id = tool_call.id
            function_name = tool_call.function.name
            raw_arguments = tool_call.function.arguments

            print(f"\nMODEL REQUESTED TOOL: {function_name}")
            print(f"MODEL ARGUMENTS: {raw_arguments}")

            utcp_tool_name = self.tool_name_mapping.get(function_name)

            if utcp_tool_name is None:
                error_message = (
                    f"Tool '{function_name}' is not in the approved "
                    "UTCP tool mapping."
                )

                logger.warning(error_message)

                tool_results.append(
                    {
                        "tool_call_id": call_id,
                        "content": json.dumps(
                            {"error": error_message}
                        ),
                    }
                )
                continue

            try:
                arguments = self._parse_tool_arguments(raw_arguments)

                print(f"EXECUTING UTCP TOOL: {utcp_tool_name}")

                result = await self.utcp_client.call_tool(
                    tool_name=utcp_tool_name,
                    tool_args=arguments,
                )

                serialized_result = self._serialize_tool_result(result)

                print("\nUTCP TOOL EXECUTION SUCCEEDED")
                print(serialized_result[:5000])

                tool_results.append(
                    {
                        "tool_call_id": call_id,
                        "content": serialized_result,
                    }
                )

                logger.info(
                    "UTCP tool executed successfully: %s",
                    utcp_tool_name,
                )

            except Exception as exc:
                logger.exception(
                    "UTCP tool execution failed: %s",
                    utcp_tool_name,
                )

                # Return the failure to the model rather than pretending
                # that the tool succeeded.
                tool_results.append(
                    {
                        "tool_call_id": call_id,
                        "content": json.dumps(
                            {
                                "error": (
                                    f"UTCP execution failed for "
                                    f"{utcp_tool_name}: {type(exc).__name__}"
                                )
                            }
                        ),
                    }
                )

        return tool_results

    
    async def run(self, user_message: str) -> str:
        """Run a multi-step Nebius and UTCP tool orchestration cycle.

        The model can request tools over multiple rounds. Each round's
        assistant message and tool results are appended to the conversation
        history so subsequent model requests can use earlier results.

        Args:
            user_message: Natural-language request from the user.

        Returns:
            The final natural-language answer from the model.

        Raises:
            ValueError: If the user message is empty.
            RuntimeError: If the model exceeds orchestration limits.
        """

        if not user_message or not user_message.strip():
            raise ValueError("User message cannot be empty.")

        await self.initialize()

        llm_tools = self.build_llm_tools()

        # Maintain the full conversation throughout the orchestration.
        messages = [
            {
                "role": "system",
                "content": (
                    "You are an AI research assistant with access to "
                    "Open Library API tools through UTCP. "
                    "Use the supplied tools when external catalogue "
                    "information is required. "
                    "You may perform multiple tool calls across multiple "
                    "rounds. Use previous tool results to determine whether "
                    "another API call is necessary. "
                    "Never invent API results, book titles, authors, "
                    "publication dates, or identifiers. "
                    "Only use the functions provided to you. "
                    "When you have sufficient information, stop calling "
                    "tools and provide a complete final answer. "
                    "If a tool fails, explain the limitation accurately."
                ),
            },
            {
                "role": "user",
                "content": user_message.strip(),
            },
        ]

        print("\nSTARTING MULTI-STEP AGENT EXECUTION")
        print("=" * 70)
        print(f"User request: {user_message}")

        for round_index in range(MAX_TOOL_ROUNDS + 1):
            print(
                f"\nMODEL REQUEST - ROUND {round_index + 1}"
            )

            assistant_message = self.llm_client.request_tool_call(
                messages=messages,
                tools=llm_tools,
            )

            tool_calls = (
                getattr(assistant_message, "tool_calls", None) or []
            )

            # No tool calls means the model has produced its final response.
            if not tool_calls:
                final_answer = (
                    getattr(assistant_message, "content", None) or ""
                ).strip()

                if not final_answer:
                    raise RuntimeError(
                        "The model returned neither tool calls "
                        "nor a final text response."
                    )

                print("\nAGENT COMPLETED")
                return final_answer

            # Do not permit an additional tool-execution round after
            # the configured maximum has been reached.
            if round_index >= MAX_TOOL_ROUNDS:
                raise RuntimeError(
                    f"Maximum tool-execution rounds reached: "
                    f"{MAX_TOOL_ROUNDS}. The model continued requesting "
                    "tools instead of producing a final answer."
                )

            if len(tool_calls) > MAX_TOOL_CALLS_PER_ROUND:
                raise RuntimeError(
                    f"The model requested {len(tool_calls)} tool calls "
                    f"in one round. Maximum allowed: "
                    f"{MAX_TOOL_CALLS_PER_ROUND}."
                )

            print(
                f"MODEL REQUESTED {len(tool_calls)} TOOL CALL(S)"
            )

            # Preserve the assistant's tool-call message in the history.
            messages.append(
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
                        for call in tool_calls
                    ],
                }
            )

            # Execute each requested function through UTCP.
            tool_results = await self.execute_tool_calls(
                assistant_message
            )

            # Append actual tool results using the matching call IDs.
            for result in tool_results:
                content = result["content"]

                # Bound the amount of tool output sent back to the model.
                if len(content) > MAX_TOOL_RESULT_CHARS:
                    content = json.dumps(
                        {
                            "truncated": True,
                            "message": (
                                "The API result exceeded the configured "
                                "size limit. Only a preview is provided."
                            ),
                            "preview": content[:MAX_TOOL_RESULT_CHARS],
                        },
                        ensure_ascii=False,
                    )

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": result["tool_call_id"],
                        "content": content,
                    }
                )

            print(
                f"ROUND {round_index + 1} COMPLETED. "
                f"Tool results added to conversation history."
            )

        raise RuntimeError(
            "Agent execution ended without producing a final response."
        )


    async def close(self) -> None:
        """Close UTCP and Nebius resources safely."""

        if self.utcp_client is not None:
            try:
                await self.utcp_client.close()
            except Exception:
                logger.exception("Failed to close the UTCP client.")
            finally:
                self.utcp_client = None

        if self.llm_client is not None:
            try:
                self.llm_client.close()
            except Exception:
                logger.exception("Failed to close the Nebius client.")



async def main() -> None:
    """Run an interactive Nebius and UTCP research assistant."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    agent = NebiusUTCPAgent()

    print("\n" + "=" * 70)
    print("       NEBIUS + UTCP INTERACTIVE RESEARCH ASSISTANT")
    print("=" * 70)
    print("Powered by Nebius Token Factory and Open Library.")
    print("\nAvailable operations:")
    print("  Search for books by topic or keyword")
    print("  Find books by title or author")
    print("  Search for authors")
    print("  Discover book editions")
    print("\nEnter 'exit' or 'quit' to stop.")
    print("=" * 70)

    try:
        # Register the Open Library API once and reuse the client.
        await agent.initialize()

        while True:
            try:
                user_query = input("\nYou: ").strip()

                if not user_query:
                    print("Please enter a query.")
                    continue

                if user_query.lower() in {"exit", "quit"}:
                    print("\nClosing the research assistant.")
                    break

                print("\nAgent: Processing your request...")

                try:
                    answer = await agent.run(user_query)

                    print("\n" + "-" * 70)
                    print("ASSISTANT RESPONSE")
                    print("-" * 70)
                    print(answer)
                    print("-" * 70)

                except Exception:
                    logger.exception("Request processing failed.")
                    print(
                        "\nThe request could not be completed. "
                        "Check the error log and try another query."
                    )

            except EOFError:
                print("\nInput stream closed. Exiting.")
                break

            except KeyboardInterrupt:
                print("\nInterrupted by user. Exiting.")
                break

    except Exception:
        logger.exception("Agent initialization failed.")
        raise

    finally:
        await agent.close()


if __name__ == "__main__":
    asyncio.run(main())



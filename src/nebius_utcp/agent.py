
"""Orchestrate Nebius DeepSeek and dynamically discovered UTCP tools."""

import asyncio
import json
import logging
import re
from typing import Any

from utcp.utcp_client import UtcpClient
from utcp_http.http_call_template import HttpCallTemplate

from nebius_utcp.llm_client import NebiusLLMClient


logger = logging.getLogger(__name__)

OPEN_LIBRARY_SPEC_URL = "https://openlibrary.org/openapi.json"


class NebiusUTCPAgent:
    """Connect Nebius tool selection with UTCP tool execution."""

    def __init__(
        self,
        llm_client: NebiusLLMClient,
        utcp_client: UtcpClient,
    ) -> None:
        """Initialize the agent with existing clients."""

        self.llm_client = llm_client
        self.utcp_client = utcp_client

        # Maps LLM-compatible names back to original UTCP names.
        self.tool_name_mapping: dict[str, str] = {}

        # Contains only tools that are allowed to be exposed to the LLM.
        self.registered_tools: dict[str, Any] = {}

    async def register_openlibrary(self) -> None:
        """Discover and register Open Library API tools."""

        manual_template = HttpCallTemplate(
            name="openlibrary",
            call_template_type="http",
            url=OPEN_LIBRARY_SPEC_URL,
            http_method="GET",
            content_type="application/json",
        )

        logger.info("Registering Open Library manual.")

        result = await self.utcp_client.register_manual(
            manual_template
        )

        if not result.success:
            raise RuntimeError(
                f"Open Library registration failed: {result.errors}"
            )

        discovered_tools = result.manual.tools

        self.registered_tools.clear()
        self.tool_name_mapping.clear()

        for tool in discovered_tools:
            template = tool.tool_call_template

            # This POC exposes only HTTP GET operations.
            # Write operations are deliberately excluded.
            http_method = getattr(
                template,
                "http_method",
                "GET",
            )

            if str(http_method).upper() != "GET":
                logger.info(
                    "Skipping non-read-only tool: %s",
                    tool.name,
                )
                continue

            # OpenAI-compatible function names should not contain dots.
            llm_name = re.sub(
                r"[^a-zA-Z0-9_-]",
                "_",
                tool.name,
            )[:64]

            if llm_name in self.tool_name_mapping:
                raise ValueError(
                    f"Tool-name collision after conversion: {llm_name}"
                )

            self.registered_tools[llm_name] = tool
            self.tool_name_mapping[llm_name] = tool.name

        if not self.registered_tools:
            raise RuntimeError(
                "No eligible read-only UTCP tools were discovered."
            )

        logger.info(
            "Registered %d read-only tools for the agent.",
            len(self.registered_tools),
        )

    
    @staticmethod
    def _serialize_input_schema(tool: Any) -> dict[str, Any]:
        """Convert a UTCP input schema into a valid JSON Schema object.

        Parameterless endpoints are represented as empty JSON objects.
        Unsupported schemas raise an error so they can be excluded safely.
        """

        inputs = tool.inputs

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
                f"Unsupported input schema for {tool.name}: "
                f"{type(inputs).__name__}"
            )

        if not isinstance(schema, dict):
            raise TypeError(
                f"Input schema for {tool.name} must be a dictionary."
            )

        schema.pop("$schema", None)

        # Some parameterless OpenAPI operations may be represented
        # with a null or otherwise non-object input schema.
        if schema.get("type") in (None, "null"):
            if not schema.get("properties"):
                return {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                }

        if schema.get("type") != "object":
            raise ValueError(
                f"Unsupported root schema type for {tool.name}: "
                f"{schema.get('type')}"
            )

        return schema


    
    def build_llm_tools(self) -> list[dict[str, Any]]:
        """Convert supported UTCP tools into LLM function definitions."""

        llm_tools = []

        for llm_name, tool in self.registered_tools.items():
            try:
                parameters = self._serialize_input_schema(tool)

                llm_tools.append(
                    {
                        "type": "function",
                        "function": {
                            "name": llm_name,
                            "description": (
                                tool.description
                                or f"Execute UTCP tool {tool.name}"
                            ),
                            "parameters": parameters,
                        },
                    }
                )

            except (TypeError, ValueError) as exc:
                logger.warning(
                    "Skipping unsupported tool schema: %s. Reason: %s",
                    tool.name,
                    exc,
                )

        if not llm_tools:
            raise RuntimeError(
                "No UTCP tools have schemas compatible with "
                "the LLM function-calling interface."
            )

        logger.info(
            "Exposing %d compatible tools to the LLM.",
            len(llm_tools),
        )

        return llm_tools


    async def execute_tool(
        self,
        llm_tool_name: str,
        arguments: dict[str, Any],
    ) -> Any:
        """Execute an allowlisted UTCP tool asynchronously."""

        if llm_tool_name not in self.tool_name_mapping:
            raise ValueError(
                f"Unregistered tool requested: {llm_tool_name}"
            )

        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be a JSON object.")

        utcp_tool_name = self.tool_name_mapping[llm_tool_name]

        logger.info(
            "Executing UTCP tool: %s",
            utcp_tool_name,
        )

        return await self.utcp_client.call_tool(
            tool_name=utcp_tool_name,
            tool_args=arguments,
        )

    async def run(self, user_message: str) -> str:
        """Execute a complete LLM-to-UTCP-to-LLM interaction."""

        if not user_message or not user_message.strip():
            raise ValueError("User message cannot be empty.")

        if not self.registered_tools:
            raise RuntimeError(
                "Register Open Library tools before running the agent."
            )

        # Step 1: Give the discovered tools to the LLM.
        llm_tools = self.build_llm_tools()

        logger.info(
            "Sending %d tools to Nebius.",
            len(llm_tools),
        )

        assistant_message = self.llm_client.request_tool_call(
            user_message=user_message,
            tools=llm_tools,
        )

        # Step 2: Handle requests that do not require a tool.
        if not assistant_message.tool_calls:
            return assistant_message.content or (
                "The model did not return a response."
            )

        tool_results = []

        # Step 3: Execute each requested UTCP tool.
        for tool_call in assistant_message.tool_calls:
            tool_call_id = tool_call.id
            llm_tool_name = tool_call.function.name

            try:
                arguments = json.loads(
                    tool_call.function.arguments or "{}"
                )

                if not isinstance(arguments, dict):
                    raise ValueError(
                        "Tool arguments must decode to a JSON object."
                    )

                result = await self.execute_tool(
                    llm_tool_name=llm_tool_name,
                    arguments=arguments,
                )

                result_content = json.dumps(
                    result,
                    ensure_ascii=False,
                    default=str,
                )

                logger.info(
                    "UTCP tool execution completed: %s",
                    llm_tool_name,
                )

            except Exception as exc:
                logger.exception(
                    "UTCP tool execution failed: %s",
                    llm_tool_name,
                )

                result_content = json.dumps(
                    {
                        "success": False,
                        "error": str(exc),
                    }
                )

            tool_results.append(
                {
                    "tool_call_id": tool_call_id,
                    "content": result_content,
                }
            )

        # Step 4: Return actual tool results to the LLM.
        # The model generates the final natural-language response.
        return self.llm_client.generate_tool_result_response(
            assistant_message=assistant_message,
            tool_results=tool_results,
        )


async def main() -> None:
    """Initialize the clients and run the Open Library POC."""

    llm_client = NebiusLLMClient()
    utcp_client = None

    try:
        utcp_client = await UtcpClient.create()

        agent = NebiusUTCPAgent(
            llm_client=llm_client,
            utcp_client=utcp_client,
        )

        await agent.register_openlibrary()

        print("\nAvailable read-only UTCP tools:")

        for llm_name, tool in agent.registered_tools.items():
            print(f"- {tool.name}")
            print(f"  Description: {tool.description}")

        # The supplied discovery output includes a subject lookup
        # endpoint, but does not establish a free-text book-search tool.
        # Use a real subject lookup to demonstrate the complete POC.
        user_query = (
            "Search Open Library for books about retrieval augmented generation. "
            "Return the most relevant books, including their titles, authors, "
            "publication years, and editions where available."
        )

        print("\nUser:", user_query)

        response = await agent.run(user_query)

        print("\nAgent response:")
        print(response)

    except Exception:
        logger.exception("Nebius UTCP agent failed.")
        raise

    finally:
        if utcp_client is not None:
            await utcp_client.close()

        llm_client.close()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    asyncio.run(main())

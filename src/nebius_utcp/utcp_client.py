
"""Inspect Open Library tools registered through UTCP."""

import asyncio
import json
import logging

from utcp.utcp_client import UtcpClient
from utcp_http.http_call_template import HttpCallTemplate


logger = logging.getLogger(__name__)

OPEN_LIBRARY_SPEC_URL = "https://openlibrary.org/openapi.json"


def serialize_schema(value):
    """Convert a schema object into JSON-serializable data."""

    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")

    if hasattr(value, "dict"):
        return value.dict()

    if isinstance(value, dict):
        return value

    return str(value)


async def main() -> None:
    """Register Open Library and inspect book-search tools."""

    client = None

    try:
        client = await UtcpClient.create()

        manual_template = HttpCallTemplate(
            name="openlibrary",
            call_template_type="http",
            url=OPEN_LIBRARY_SPEC_URL,
            http_method="GET",
            content_type="application/json",
        )

        print("Registering Open Library...")

        result = await client.register_manual(manual_template)

        if not result.success:
            raise RuntimeError(
                f"Registration failed: {result.errors}"
            )

        tools = result.manual.tools

        print(f"\nRegistration successful: {len(tools)} tools")

        # Identify tools whose names or descriptions suggest book search.
        candidates = [
            tool
            for tool in tools
            if "search" in (
                f"{tool.name} {tool.description}"
            ).lower()
            and "book" in (
                f"{tool.name} {tool.description}"
            ).lower()
        ]

        if not candidates:
            print("\nNo book-search candidates found.")
            print("Available tool names:")

            for tool in tools:
                print(f"- {tool.name}")

            return

        print(f"\nBook-search candidates: {len(candidates)}")

        for tool in candidates[:5]:
            print("\n" + "=" * 60)
            print(f"Tool name: {tool.name}")
            print(f"Description: {tool.description}")
            print("Input schema:")

            print(
                json.dumps(
                    serialize_schema(tool.inputs),
                    indent=2,
                    default=str,
                )
            )

    except Exception:
        logger.exception("UTCP tool inspection failed.")
        raise

    finally:
        if client is not None:
            await client.close()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    asyncio.run(main())

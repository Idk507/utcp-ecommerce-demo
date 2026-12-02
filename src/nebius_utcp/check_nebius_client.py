
"""Verify the configured Nebius model through the existing client."""

import logging

from nebius_utcp.llm_client import NebiusLLMClient


def main() -> None:
    """Run a minimal Nebius connectivity test."""

    logging.basicConfig(level=logging.INFO)

    client = NebiusLLMClient()

    try:
        response = client.generate(
            "Explain UTCP in two simple sentences."
        )

        print("\nNebius response:")
        print(response)

    except Exception:
        logging.exception("Nebius client verification failed.")
        raise

    finally:
        client.close()


if __name__ == "__main__":
    main()

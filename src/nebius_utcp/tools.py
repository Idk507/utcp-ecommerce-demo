
"""Application tools that can be invoked by the LLM."""

from typing import Any


# Simulated inventory database.
# In a later session, we will replace this with an actual REST API.
INVENTORY: dict[str, int] = {
    "laptop": 25,
    "keyboard": 100,
    "mouse": 75,
    "monitor": 40,
}


def get_inventory(product_name: str) -> dict[str, Any]:
    """Return the available inventory quantity for a product.

    Args:
        product_name: Name of the product to look up.

    Returns:
        A dictionary containing the product and its available quantity.

    Raises:
        ValueError: If the product name is empty or unknown.
    """
    normalized_name = product_name.strip().lower()

    if not normalized_name:
        raise ValueError("Product name cannot be empty.")

    if normalized_name not in INVENTORY:
        raise ValueError(f"Unknown product: {normalized_name}")

    return {
        "product": normalized_name,
        "quantity": INVENTORY[normalized_name],
    }


if __name__ == "__main__":
    # Test the function independently before connecting the LLM.
    try:
        result = get_inventory("laptop")
        print("Tool execution successful:")
        print(result)
    except ValueError as exc:
        print(f"Tool execution failed: {exc}")

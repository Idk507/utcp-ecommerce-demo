
"""JSON schemas describing the functions available to the LLM."""

INVENTORY_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_inventory",
            "description": (
                "Retrieve the available inventory quantity "
                "for a specific product."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "product_name": {
                        "type": "string",
                        "description": "The product name to look up.",
                    }
                },
                "required": ["product_name"],
                "additionalProperties": False,
            },
        },
    }
]

import json
import re
import logging
from typing import TypeVar, Type
from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

# TypeVar lets us write a generic function that returns the same type
# it receives as input. parse_response(SentimentResult, ...) returns
# a SentimentResult, not just a BaseModel. Fully typed, fully safe.
T = TypeVar("T", bound=BaseModel)


class ParseError(Exception):
    """Raised when LLM output cannot be parsed into the target schema."""
    pass


def extract_json(text: str) -> str:
    """
    Extract JSON from LLM output that may contain markdown fences
    or surrounding prose.

    LLMs often return:
        Sure! Here is the JSON:
```json
        {"sentiment": "positive"}
```

    This function strips everything outside the JSON object.
    """
    # Try to find a markdown-fenced JSON block first
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        return fenced.group(1)

    # Fall back to finding the outermost { ... } block
    start = text.find("{")
    end   = text.rfind("}") + 1
    if start != -1 and end > start:
        return text[start:end]

    raise ParseError(f"No JSON object found in LLM output: {text[:200]!r}")


def parse_response(schema: Type[T], text: str) -> T:
    """
    Parse and validate raw LLM text into a typed Pydantic schema.

    Args:
        schema: The Pydantic model class to validate against.
        text:   Raw string response from the LLM.

    Returns:
        A validated instance of schema.

    Raises:
        ParseError: If JSON extraction or schema validation fails.
    """
    try:
        raw_json = extract_json(text)
    except ParseError as e:
        raise ParseError(f"JSON extraction failed: {e}") from e

    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError as e:
        raise ParseError(
            f"Invalid JSON from LLM: {e}\nRaw: {raw_json[:200]!r}"
        ) from e

    try:
        return schema.model_validate(data)
    except ValidationError as e:
        # Pydantic's error messages are already excellent —
        # we just re-wrap them in our own exception type.
        raise ParseError(
            f"Schema validation failed for {schema.__name__}:\n{e}"
        ) from e


def build_json_prompt(schema: Type[BaseModel], task_prompt: str) -> str:
    """
    Wrap a task prompt with instructions to return valid JSON
    matching the given schema.

    This is the standard technique for structured LLM output —
    you describe the exact shape of the JSON you want in the prompt.

    Args:
        schema:      Pydantic model whose fields define the JSON shape.
        task_prompt: The actual task e.g. "Analyse the sentiment of: ..."

    Returns:
        A combined prompt string ready to send to the LLM.
    """
    # Build a schema description from Pydantic's model fields
    fields_desc = []
    for name, field in schema.model_fields.items():
        annotation = field.annotation
        desc = field.description or ""
        fields_desc.append(f'  "{name}": <{annotation}> — {desc}')

    schema_str = "{\n" + "\n".join(fields_desc) + "\n}"

    return (
        f"{task_prompt}\n\n"
        f"Respond with ONLY a valid JSON object matching this exact shape:\n"
        f"{schema_str}\n\n"
        f"Do not include any explanation, markdown, or text outside the JSON."
    )
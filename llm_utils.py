import json
import os
import re
import time
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
SUPPORTED_SENTIMENTS = ("positive", "neutral", "negative")


def get_model_id() -> str:
    return os.getenv("MODEL_ID", "").strip() or "SET_MODEL_ID_IN_ENV"


def _client():
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "PASTE_YOUR_GEMINI_API_KEY_HERE":
        raise ValueError("Set GEMINI_API_KEY in your local .env file.")
    return genai.Client(api_key=api_key)


def count_tokens(text: str) -> int:
    """Return an approximate whitespace token count when API metadata is unavailable."""
    return len(str(text).split())


def generate_response(
    prompt: str,
    temperature: float = 0.2,
    top_p: float = 0.95,
    top_k: int | None = None,
    max_output_tokens: int = 256,
    system_instruction: str | None = None,
    model_id: str | None = None,
) -> dict[str, Any]:
    """Generate one Gemini response and return text, usage and latency metadata."""
    model = model_id or get_model_id()
    if model == "SET_MODEL_ID_IN_ENV":
        raise ValueError("Set MODEL_ID to a currently available Gemini Flash model in .env.")
    config_args = {
        "temperature": float(temperature),
        "top_p": float(top_p),
        "max_output_tokens": int(max_output_tokens),
    }
    if top_k is not None:
        config_args["top_k"] = int(top_k)
    if system_instruction:
        config_args["system_instruction"] = system_instruction

    client = _client()
    start = time.perf_counter()
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(**config_args),
    )
    latency = time.perf_counter() - start
    usage = getattr(response, "usage_metadata", None)
    return {
        "text": response.text or "",
        "input_tokens": getattr(usage, "prompt_token_count", None),
        "output_tokens": getattr(usage, "candidates_token_count", None),
        "latency_seconds": latency,
        "model_id": model,
    }


def build_classification_prompt(tweet: str) -> str:
    return f"""You are an airline customer-feedback analyst.
Classify the sentiment of the tweet into exactly one label:
positive, neutral, or negative.

Return only valid JSON in this format:
{{"sentiment": "positive|neutral|negative", "explanation": "one short sentence"}}

Tweet: {tweet}
"""


def parse_classification(raw_text: str) -> dict[str, str]:
    """Parse JSON safely; mark unparseable or unsupported labels as invalid."""
    text = raw_text.strip()
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return {"sentiment": "invalid", "explanation": "The response was not valid JSON."}
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"sentiment": "invalid", "explanation": "The response contained invalid JSON."}
    label = str(payload.get("sentiment", "")).lower().strip()
    if label not in SUPPORTED_SENTIMENTS:
        return {"sentiment": "invalid", "explanation": "The sentiment label was not supported."}
    return {
        "sentiment": label,
        "explanation": str(payload.get("explanation", "")).strip(),
    }


def classify_tweet(tweet: str) -> dict[str, str]:
    prompt = build_classification_prompt(tweet)
    result = generate_response(prompt, temperature=0.0, max_output_tokens=128)
    parsed = parse_classification(result["text"])
    return {
        **parsed,
        "prompt": prompt,
        "raw_response": result["text"],
    }

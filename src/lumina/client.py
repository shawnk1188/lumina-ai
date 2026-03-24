import time
import httpx

from lumina.config import settings


class OllamaError(Exception):
    """Raised when the Ollama API returns an error."""
    pass


class OllamaClient:
    """
    Async HTTP client for the Ollama REST API.

    Handles connection, inference, and basic error handling.
    All methods are async — use with asyncio or an async framework.

    Example:
        async with OllamaClient() as client:
            response = await client.generate("llama3.2:3b", "Hello!")
            print(response.text)
    """

    def __init__(
        self,
        base_url: str | None = None,
        timeout: int | None = None,
    ):
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.timeout = timeout or settings.timeout
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> "OllamaClient":
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=self.timeout,
        )
        return self

    async def __aexit__(self, *args) -> None:
        if self._client:
            await self._client.aclose()

    def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None:
            raise RuntimeError(
                "OllamaClient must be used as an async context manager. "
                "Use: async with OllamaClient() as client: ..."
            )
        return self._client

    async def health_check(self) -> bool:
        """
        Check if the Ollama server is reachable.
        Returns True if healthy, False otherwise.
        """
        client = self._ensure_client()
        try:
            response = await client.get("/")
            return response.status_code == 200
        except httpx.ConnectError:
            return False

    async def list_models(self) -> list[dict]:
        """
        Return all models currently pulled in Ollama.
        Equivalent to `ollama list` on the CLI.
        """
        client = self._ensure_client()
        try:
            response = await client.get("/api/tags")
            response.raise_for_status()
            return response.json().get("models", [])
        except httpx.HTTPStatusError as e:
            raise OllamaError(f"Failed to list models: {e}") from e

    async def generate(
        self,
        prompt: str,
        model: str | None = None,
        system: str | None = None,
        temperature: float = 0.7,
    ) -> "InferenceResult":
        """
        Run a single inference call against a local model.

        Args:
            prompt:      The user prompt to send.
            model:       Model name — defaults to settings.default_model.
            system:      Optional system prompt.
            temperature: Sampling temperature (0.0 = deterministic, 1.0 = creative).

        Returns:
            InferenceResult with text, timings, and token counts.

        Raises:
            OllamaError: If the model is not found or inference fails.
        """
        client = self._ensure_client()
        model = model or settings.default_model

        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature},
        }
        if system:
            payload["system"] = system

        started_at = time.perf_counter()

        try:
            response = await client.post("/api/generate", json=payload)
            response.raise_for_status()
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                raise OllamaError(
                    f"Model '{model}' not found. "
                    f"Run: ollama pull {model}"
                ) from e
            raise OllamaError(f"Inference failed: {e}") from e

        elapsed = time.perf_counter() - started_at
        data = response.json()

        return InferenceResult(
            text=data["response"],
            model=model,
            prompt=prompt,
            total_duration_s=elapsed,
            prompt_tokens=data.get("prompt_eval_count", 0),
            completion_tokens=data.get("eval_count", 0),
            tokens_per_second=_safe_tps(
                data.get("eval_count", 0),
                data.get("eval_duration", 1),
            ),
        )


class InferenceResult:
    """
    Structured result from a single inference call.
    Carries the response text plus all timing and token metadata.
    """

    def __init__(
        self,
        text: str,
        model: str,
        prompt: str,
        total_duration_s: float,
        prompt_tokens: int,
        completion_tokens: int,
        tokens_per_second: float,
    ):
        self.text = text
        self.model = model
        self.prompt = prompt
        self.total_duration_s = round(total_duration_s, 3)
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.tokens_per_second = round(tokens_per_second, 2)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def __repr__(self) -> str:
        return (
            f"InferenceResult("
            f"model={self.model!r}, "
            f"tokens={self.total_tokens}, "
            f"tps={self.tokens_per_second}, "
            f"duration={self.total_duration_s}s)"
        )


def _safe_tps(eval_count: int, eval_duration_ns: int) -> float:
    """Convert Ollama's nanosecond eval_duration to tokens per second."""
    if eval_duration_ns <= 0:
        return 0.0
    return eval_count / (eval_duration_ns / 1_000_000_000)
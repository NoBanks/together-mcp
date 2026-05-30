"""Together AI API client."""

import os
from typing import Any

import httpx

TOGETHER_API_BASE_DEFAULT = "https://api.together.ai/v1"
TOGETHER_API_KEY_ENV = "TOGETHER_API_KEY"
TOGETHER_API_BASE_ENV = "TOGETHER_API_BASE"
TOGETHER_ALLOW_FINETUNE_ENV = "TOGETHER_ALLOW_FINETUNE"


class TogetherAPIError(Exception):
    """Raised when the Together AI API returns an error."""

    def __init__(self, message: str, status_code: int | None = None, response_body: dict[str, Any] | None = None):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.response_body = response_body


class TogetherClient:
    """Async client for Together AI REST API. OpenAI-compatible shape."""

    def __init__(self):
        api_key = os.environ.get(TOGETHER_API_KEY_ENV)
        if not api_key:
            raise ValueError("TOGETHER_API_KEY environment variable is required")
        self._api_key = api_key
        self._base_url = os.environ.get(TOGETHER_API_BASE_ENV, TOGETHER_API_BASE_DEFAULT)
        self._finetune_enabled = os.environ.get(TOGETHER_ALLOW_FINETUNE_ENV, "false").lower() == "true"
        self._client: httpx.AsyncClient | None = None

    @property
    def finetune_enabled(self) -> bool:
        """Check whether fine-tune job creation is enabled via env var."""
        return self._finetune_enabled

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    async def _get_http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                headers=self._headers(),
                timeout=httpx.Timeout(120.0, connect=10.0),
            )
        return self._client

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _handle_response(self, response: httpx.Response) -> dict[str, Any]:
        if response.status_code == 204:
            return {"success": True}
        try:
            body = response.json()
        except Exception:
            body = {"raw": response.text}

        if response.status_code >= 400:
            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After", "30")
                try:
                    retry_seconds = int(retry_after)
                except ValueError:
                    retry_seconds = 30
                return {"error": "rate_limited", "retry_after_seconds": retry_seconds}
            raise TogetherAPIError(
                message=f"Together AI API error: {response.status_code}",
                status_code=response.status_code,
                response_body=body,
            )
        return body

    async def get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        client = await self._get_http()
        response = await client.get(path, params=params)
        return self._handle_response(response)

    async def post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        client = await self._get_http()
        response = await client.post(path, json=body)
        return self._handle_response(response)

"""LlamaParse cloud adapter: turns a diagram or image into descriptive text.

Flow (docs: developers.llamaindex.ai/llamaparse): upload -> poll job -> fetch markdown.
Endpoints are unverified against the live service until the 10-image check is run.
"""

import time
from typing import Callable, Optional, Tuple

import httpx

DEFAULT_URL = "https://api.cloud.llamaindex.ai"
MAX_IMAGE_BYTES = 5_000_000


class DescribeError(RuntimeError):
    """The image could not be described."""


def download_image(url: str) -> Tuple[bytes, str]:
    with httpx.Client(timeout=30.0, follow_redirects=False) as client:
        response = client.get(url)
    response.raise_for_status()
    if not response.headers.get("content-type", "").startswith("image/"):
        raise OSError(f"not an image: {response.headers.get('content-type')}")
    if len(response.content) > MAX_IMAGE_BYTES:
        raise OSError("image too large")
    return response.content, url.rsplit("/", 1)[-1].split("?")[0] or "image"


class LlamaParseDescriber:
    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_URL,
        download: Callable[[str], Tuple[bytes, str]] = download_image,
        sleep: Callable[[float], None] = time.sleep,
        poll_interval: float = 2.0,
        max_polls: int = 60,
        timeout_seconds: float = 60.0,
    ):
        self._base = base_url.rstrip("/") + "/api/v1/parsing"
        self._client = httpx.Client(headers={"Authorization": f"Bearer {api_key}"}, timeout=timeout_seconds)
        self._download, self._sleep = download, sleep
        self._poll_interval, self._max_polls = poll_interval, max_polls

    def describe(self, image_url: str) -> Optional[str]:
        try:
            content, filename = self._download(image_url)
        except Exception as exc:  # noqa: BLE001
            raise DescribeError(f"could not download {image_url}: {exc}") from exc
        try:
            job_id = self._upload(content, filename)
            self._wait(job_id)
            result = self._client.get(f"{self._base}/job/{job_id}/result/markdown")
            result.raise_for_status()
            return result.json().get("markdown")
        except httpx.HTTPError as exc:
            raise DescribeError(f"llamaparse request failed: {exc}") from exc

    def _upload(self, content: bytes, filename: str) -> str:
        response = self._client.post(f"{self._base}/upload", files={"file": (filename, content)})
        response.raise_for_status()
        return response.json()["id"]

    def _wait(self, job_id: str) -> None:
        for _ in range(self._max_polls):
            response = self._client.get(f"{self._base}/job/{job_id}")
            response.raise_for_status()
            status = response.json().get("status")
            if status == "SUCCESS":
                return
            if status in ("ERROR", "CANCELED"):
                raise DescribeError(f"llamaparse job ended with status {status}")
            self._sleep(self._poll_interval)
        raise DescribeError("llamaparse job timed out")

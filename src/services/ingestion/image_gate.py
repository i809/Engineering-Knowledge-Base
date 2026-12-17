"""Image gate: decide whether an image is worth the cost of describing it.

Checks run from cheapest to dearest: URL name rules (service.py), the SVG text rule
below (free, no network), then a classifier for what is still unclear.
"""

import re
import time
from typing import Callable, Optional, Tuple
from urllib.parse import urlparse

import httpx
from src.services.ingestion.llamaparse import download_image

DEFAULT_URL = "https://api.cloud.llamaindex.ai"

# An SVG with at least this many labels and characters of label text is a diagram.
SVG_MIN_LABELS = 4
SVG_MIN_LABEL_CHARS = 40
# Below this much label text and this few shapes it is an icon or a logo.
SVG_ICON_MAX_LABEL_CHARS = 20
SVG_ICON_MAX_PATHS = 12

_TEXT = re.compile(r"<text\b[^>]*>(.*?)</text>", re.S | re.I)
_TAG = re.compile(r"<[^>]+>")
_PATH = re.compile(r"<path\b", re.I)
_RASTER = re.compile(r"<image\b", re.I)


def svg_verdict(svg_text: str) -> Optional[bool]:
    """True: a labelled diagram. False: an icon or logo. None: cannot tell from the text.

    Read as plain text, never parsed as XML, so entity bombs and similar tricks do nothing.
    """
    if "<svg" not in svg_text.lower():
        return None
    labels = [_TAG.sub("", m).strip() for m in _TEXT.findall(svg_text)]
    labels = [label for label in labels if label]
    label_chars = sum(len(label) for label in labels)
    if len(labels) >= SVG_MIN_LABELS and label_chars >= SVG_MIN_LABEL_CHARS:
        return True
    if _RASTER.search(svg_text):
        return None  # a picture inside the SVG: the text says nothing about it
    if label_chars < SVG_ICON_MAX_LABEL_CHARS and len(_PATH.findall(svg_text)) <= SVG_ICON_MAX_PATHS:
        return False
    return None


class ClassifyError(RuntimeError):
    """The classifier could not give an answer. Callers fail open: they describe the image."""


_RULES = [
    {
        "type": "diagram",
        "description": "A technical diagram, architecture or flow chart, or a data chart or table "
        "that explains how something works or compares numbers.",
    },
    {
        "type": "other",
        "description": "A logo, icon, photo, illustration, UI screenshot or decorative graphic.",
    },
]


class LlamaClassifyGate:
    """LlamaCloud Classify (FAST mode): is this image a diagram? Takes files, not URLs.

    Flow, as observed on the live API: upload (purpose=classify) -> create job -> poll.
    No rule matching comes back as type None, which counts as "not a diagram".
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_URL,
        download: Callable[[str], Tuple[bytes, str]] = download_image,
        sleep: Callable[[float], None] = time.sleep,
        poll_interval: float = 1.5,
        max_polls: int = 80,
        timeout_seconds: float = 60.0,
    ):
        self._base = base_url.rstrip("/")
        self._client = httpx.Client(headers={"Authorization": f"Bearer {api_key}"}, timeout=timeout_seconds)
        self._download, self._sleep = download, sleep
        self._poll_interval, self._max_polls = poll_interval, max_polls

    def __call__(self, image_url: str) -> bool:
        try:
            content, filename = self._download(image_url)
            file_id = self._post(
                "/api/v1/beta/files", data={"purpose": "classify"}, files={"file": (filename, content)}
            )["id"]
            job_id = self._post(
                "/api/v2/classify",
                json={"file_input": file_id, "configuration": {"rules": _RULES, "mode": "FAST"}},
            )["id"]
            return self._wait(job_id) == "diagram"
        except ClassifyError:
            raise
        except Exception as exc:  # noqa: BLE001 - any failure means "no answer", never a crash
            raise ClassifyError(f"classify failed for {image_url}: {exc}") from exc

    def _post(self, path: str, **kwargs) -> dict:
        response = self._client.post(self._base + path, **kwargs)
        response.raise_for_status()
        return response.json()

    def _wait(self, job_id: str) -> Optional[str]:
        for _ in range(self._max_polls):
            response = self._client.get(f"{self._base}/api/v2/classify/{job_id}")
            response.raise_for_status()
            body = response.json()
            status = body.get("status")
            if status == "COMPLETED":
                return (body.get("result") or {}).get("type")
            if status in ("ERROR", "FAILED", "CANCELLED"):
                raise ClassifyError(f"classify job ended with status {status}")
            self._sleep(self._poll_interval)
        raise ClassifyError("classify job timed out")


class ImageGate:
    """SVG text rule first (free), then the classifier for anything still unclear.

    Without a classifier, unclear images are let through: describing a logo costs
    credits, losing a diagram costs content.
    """

    def __init__(
        self,
        download: Callable[[str], Tuple[bytes, str]] = download_image,
        classify: Optional[Callable[[str], bool]] = None,
    ):
        self._download, self._classify = download, classify

    def __call__(self, image_url: str) -> bool:
        if urlparse(image_url).path.lower().endswith(".svg"):
            content, _ = self._download(image_url)
            verdict = svg_verdict(content.decode("utf-8", errors="ignore"))
            if verdict is not None:
                return verdict
        return self._classify(image_url) if self._classify else True

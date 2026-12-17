"""Factory for creating NVIDIA NIM LLM client instances."""

import logging
from typing import Optional

from src.config import NVIDIANIMSettings, get_settings
from src.services.nvidia_nim.client import NVIDIANIMClient

logger = logging.getLogger(__name__)


def make_nvidia_nim_client(settings: Optional[NVIDIANIMSettings] = None) -> NVIDIANIMClient:
    """Factory function to create NVIDIA NIM LLM client.

    Args:
        settings: NVIDIA NIM configuration settings

    Returns:
        Configured NVIDIANIMClient instance
    """
    if settings is None:
        settings = get_settings().nvidia_nim

    logger.info(
        f"Creating NVIDIA NIM client: base_url={settings.base_url}, "
        f"model={settings.model}, stream={settings.stream}"
    )

    client = NVIDIANIMClient(
        base_url=settings.base_url,
        api_key=settings.api_key,
        model=settings.model,
        temperature=settings.temperature,
        top_p=settings.top_p,
        max_tokens=settings.max_tokens,
        timeout_seconds=settings.timeout_seconds,
        stream=settings.stream,
        health_check_enabled=settings.health_check_enabled,
    )

    return client
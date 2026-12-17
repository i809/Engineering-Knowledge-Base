"""Build the Telegram bot from settings; None means the bot is switched off."""

from typing import Any, Optional

from src.config import Settings
from src.services.telegram.bot import TelegramBot


def make_telegram_service(
    settings: Settings,
    repo: Any,
    search: Any,
    nim: Optional[Any],
    manager: Any,
    tracer: Optional[Any] = None,
) -> Optional[TelegramBot]:
    cfg = settings.telegram
    if not cfg.enabled or not cfg.bot_token:
        return None
    return TelegramBot(
        bot_token=cfg.bot_token,
        owner_user_id=cfg.owner_user_id,
        repo=repo,
        manager=manager,
        search=search,
        nim=nim,
        tracer=tracer,
    )

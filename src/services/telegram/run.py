"""Standalone Telegram service: polling bot plus the background ingestion loop.

    uv run python -m src.services.telegram.run

The API never starts this (T031): one process owns polling, so restarts of the API
do not drop messages or duplicate updates.
"""

import asyncio
import logging
import signal
import sys

from src.config import get_settings
from src.db.factory import make_database
from src.observability.logging import configure_logging
from src.repositories.knowledge import KnowledgeRepository
from src.services.cache.factory import make_query_embedding_cache
from src.services.embeddings.sentence_transformers.factory import (
    make_embeddings_service,
    make_models_client,
)
from src.services.ingestion.factory import make_job_worker, make_searchers
from src.services.ingestion.manager import SourceManager
from src.services.ingestion.runner import JobRunner
from src.services.langfuse.client import LangfuseTracer
from src.services.nvidia_nim.factory import make_nvidia_nim_client
from src.services.reranker.factory import make_reranker_client
from src.services.search.service import SearchService
from src.services.telegram.bot import TelegramBot
from src.services.telegram.commands import format_outcome
from src.services.telegram.factory import make_telegram_service
from telegram.ext import Application, CallbackQueryHandler, CommandHandler, MessageHandler, filters

logger = logging.getLogger(__name__)


def _register(application: Application, bot: TelegramBot) -> None:
    application.add_handler(CommandHandler("start", bot.guarded(bot.start_command)))
    application.add_handler(CommandHandler("help", bot.guarded(bot.start_command)))
    application.add_handler(CommandHandler("sources", bot.guarded(bot.sources_command)))
    application.add_handler(CommandHandler("add", bot.guarded(bot.add_command)))
    application.add_handler(CommandHandler("remove", bot.guarded(bot.remove_command)))
    application.add_handler(CommandHandler("enable", bot.guarded(bot.enable_command)))
    application.add_handler(CommandHandler("delete", bot.guarded(bot.delete_command)))
    application.add_handler(CommandHandler("jobs", bot.guarded(bot.jobs_command)))
    application.add_handler(CallbackQueryHandler(bot.guarded(bot.feedback_callback), pattern=r"^fb:"))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, bot.guarded(bot.text_message)))


async def serve(settings=None) -> int:
    settings = settings or get_settings()
    cfg = settings.telegram
    if not cfg.enabled:
        logger.info("Telegram is disabled (TELEGRAM__ENABLED=false); nothing to do")
        return 0
    if not cfg.bot_token:
        logger.error("TELEGRAM__BOT_TOKEN is empty: cannot start polling")
        return 1
    if not cfg.owner_user_id:
        logger.error("TELEGRAM__OWNER_USER_ID is not set: refusing to serve anyone")
        return 1

    database = make_database()
    repo = KnowledgeRepository(database.get_session)
    models_client = make_models_client(settings)
    embedder = make_embeddings_service(
        settings, models_client, query_cache=make_query_embedding_cache(settings)
    )
    search = SearchService(
        repo=repo,
        embeddings=embedder,
        reranker=make_reranker_client(settings, models_client),
        cooldown_seconds=settings.modal.cooldown_seconds,
        low_confidence_threshold=settings.reranker.low_confidence_threshold,
        rrf_candidates=settings.vector_search.rrf_candidates,
        modal_cost_per_second=settings.modal.cost_per_second,
    )
    nim = make_nvidia_nim_client(settings.nvidia_nim)
    manager = SourceManager(repo, make_searchers(settings.ingestion))
    tracer = LangfuseTracer(settings)
    worker = make_job_worker(settings, repo, embedder, tracer=tracer)
    bot = make_telegram_service(settings, repo, search, nim, manager, tracer=tracer)

    application = Application.builder().token(cfg.bot_token).build()
    _register(application, bot)

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(signum, stop.set)

    async def notify(outcome) -> None:
        await application.bot.send_message(chat_id=cfg.owner_user_id, text=format_outcome(outcome))

    runner = asyncio.create_task(JobRunner(worker, notify=notify).run(stop))

    await application.initialize()
    await application.start()
    await application.updater.start_polling(drop_pending_updates=False)
    logger.info("Telegram service running for owner %s", cfg.owner_user_id)

    await stop.wait()
    logger.info("Shutting down Telegram service")

    await application.updater.stop()
    await application.stop()
    await application.shutdown()
    await runner
    tracer.shutdown()
    await nim.close()
    models_client.close()
    database.teardown()
    return 0


def main() -> int:
    configure_logging()
    return asyncio.run(serve())


if __name__ == "__main__":
    sys.exit(main())

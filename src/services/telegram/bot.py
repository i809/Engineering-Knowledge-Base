"""Telegram bot: owner-only source management plus RAG answers.

One person is served (the configured owner). Commands are thin: they call the same
SourceManager, repository and SearchService the API uses, and format the result.
"""

import asyncio
import logging
import time
import uuid
from typing import Any, Callable, Dict, Optional

from src.services.ingestion.manager import AddResult, SourceManager
from src.services.ingestion.resolver import ResolveError
from src.services.langfuse.tracer import RAGTracer
from src.services.nvidia_nim.prompts import RAGPromptBuilder
from src.services.search.service import (
    NO_RELIABLE_ANSWER_TEXT,
    is_low_confidence_no_answer,
)
from src.services.telegram.commands import format_add, format_jobs, format_outcome, format_sources
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import ContextTypes

logger = logging.getLogger(__name__)

MAX_PENDING_FEEDBACK = 200

HELP = (
    "Commands:\n"
    "/sources - list sources and their state\n"
    "/add <url> - add a site by page URL\n"
    "add <company name> - find and add a company's site\n"
    "/remove <domain> - stop ingesting a source\n"
    "/enable <domain> - turn a source back on\n"
    "/delete <domain> - permanently delete a source and its documents\n"
    "/jobs - recent ingestion jobs"
)

NO_HITS = "No relevant documents found. Add a source with /add <url> first."


class TelegramBot:
    def __init__(
        self,
        bot_token: str,
        owner_user_id: int,
        repo: Any,
        manager: SourceManager,
        search: Any,
        nim: Optional[Any] = None,
        tracer: Optional[Any] = None,
    ):
        self.bot_token = bot_token
        self.owner_user_id = owner_user_id
        self.repo = repo
        self.manager = manager
        self.search = search
        self.nim = nim
        self.tracer = tracer
        self._prompts = RAGPromptBuilder()
        # One owner, one pending confirmation. Cleared on yes/no or a new request.
        self._pending: Optional[dict] = None
        # Short-lived answer context for the thumbs buttons (token -> answer details).
        self._pending_feedback: Dict[str, dict] = {}

    # ------------------------------------------------------------------ access

    def is_owner(self, user_id: Optional[int]) -> bool:
        """Fail closed: an unset owner (0) refuses everyone, including user 0."""
        return bool(self.owner_user_id) and user_id == self.owner_user_id

    def guarded(self, handler: Callable) -> Callable:
        async def wrapper(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
            user = update.effective_user
            if not self.is_owner(user.id if user else None):
                await self._reply(update, "Not authorized.")
                return
            await handler(update, context)

        wrapper.__name__ = getattr(handler, "__name__", "handler")
        return wrapper

    # ---------------------------------------------------------------- commands

    async def start_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        await self._reply(update, HELP)

    async def sources_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        sources = await asyncio.to_thread(self.repo.list_sources)
        await self._reply(update, format_sources(sources))

    async def jobs_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        jobs = await asyncio.to_thread(self.repo.list_jobs)
        await self._reply(update, format_jobs(jobs))

    async def add_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        args = context.args or []
        if not args:
            await self._reply(update, "Usage: /add <url>  (or send: add <company name>)")
            return
        url = args[0]
        if not url.startswith(("http://", "https://")):
            await self._reply(update, "That is not a URL. Send /add https://... or 'add <company name>'.")
            return
        self._pending = None
        try:
            result = await asyncio.to_thread(self.manager.add_by_url, url)
        except Exception as exc:  # noqa: BLE001 - report, do not crash the bot
            logger.exception("add by url failed: %s", url)
            await self._reply(update, f"Could not add {url}: {exc}")
            return
        await self._reply(update, format_add(result))

    async def remove_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        domain = self._domain_arg(context)
        if domain is None:
            await self._reply(update, "Usage: /remove <domain>")
            return
        removed = await asyncio.to_thread(self.repo.set_source_enabled, domain, False)
        if not removed:
            await self._reply(update, f"No source {domain}.")
            return
        await self._reply(
            update,
            f"{domain} is disabled: it no longer appears in search and is not ingested. "
            f"Turn it back on with /enable {domain}, or remove it permanently with /delete {domain}.",
        )

    async def enable_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        domain = self._domain_arg(context)
        if domain is None:
            await self._reply(update, "Usage: /enable <domain>")
            return
        enabled = await asyncio.to_thread(self.repo.set_source_enabled, domain, True)
        if not enabled:
            await self._reply(update, f"No source {domain}.")
            return
        await self._reply(update, f"{domain} is enabled again. Send /jobs to watch its next run.")

    async def delete_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        domain = self._domain_arg(context)
        if domain is None:
            await self._reply(update, "Usage: /delete <domain>")
            return
        self._pending = {"action": "delete", "domain": domain}
        await self._reply(
            update,
            f"This permanently deletes {domain}, its documents and its chunks. "
            f"Reply yes to confirm, or no to cancel.",
        )

    # -------------------------------------------------------------- free text

    async def text_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        text = (update.effective_message.text or "").strip()
        lowered = text.lower()

        if self._pending is not None:
            if lowered in ("yes", "y"):
                await self._confirm(update)
                return
            if lowered in ("no", "n", "cancel"):
                self._pending = None
                await self._reply(update, "Cancelled.")
                return
            self._pending = None

        if lowered in ("/sources", "sources", "list sources"):
            await self.sources_command(update, context)
            return
        if lowered in ("/jobs", "jobs"):
            await self.jobs_command(update, context)
            return
        if lowered.startswith("add "):
            await self._add_by_name(update, text[4:].strip())
            return

        await self._answer(update, text)

    # ---------------------------------------------------------------- internals

    async def _confirm(self, update: Update) -> None:
        pending, self._pending = self._pending, None
        if pending["action"] == "delete":
            removed = await asyncio.to_thread(self.repo.delete_source, pending["domain"])
            if removed:
                await self._reply(update, f"{pending['domain']} deleted.")
            else:
                await self._reply(update, f"No source {pending['domain']}.")
            return

        try:
            result = await asyncio.to_thread(
                self.manager.add_domain, pending["domain"], pending.get("name")
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("add by name failed: %s", pending)
            await self._reply(update, f"Could not add {pending['domain']}: {exc}")
            return
        await self._reply(update, format_add(result))

    async def _add_by_name(self, update: Update, name: str) -> None:
        if not name:
            await self._reply(update, "Usage: add <company name>")
            return
        try:
            domain = await asyncio.to_thread(self.manager.resolve_name, name)
        except ResolveError:
            await self._reply(update, f"Could not find an official site for {name}.")
            return
        except Exception as exc:  # noqa: BLE001 - search providers can fail
            logger.exception("resolve failed: %s", name)
            await self._reply(update, f"Could not look up {name}: {exc}")
            return

        self._pending = {"action": "add", "domain": domain, "name": name}
        await self._reply(
            update,
            f"{name} looks like {domain}. Reply yes to add it and start ingesting, or no to cancel.",
        )

    async def _answer(self, update: Update, question: str) -> None:
        if not question:
            return
        if self.tracer is None:
            await self._answer_traced(update, question, None, None, None, time.time())
            return
        rag = RAGTracer(self.tracer)
        with rag.trace_request(f"telegram:{self.owner_user_id}", question) as trace:
            trace_id = self.tracer.get_trace_id()
            await self._answer_traced(update, question, rag, trace, trace_id, time.time())

    async def _answer_traced(self, update, question, rag, trace, trace_id, started) -> None:
        result = await self._search(question, rag, trace)
        if is_low_confidence_no_answer(result):
            await self._reply(update, NO_RELIABLE_ANSWER_TEXT)
            return
        if not result.hits:
            await self._reply(update, NO_HITS)
            return

        sources = list(dict.fromkeys(h.get("content_url") for h in result.hits if h.get("content_url")))
        citations = "\n".join(f"- {url}" for url in sources)
        note = " (keyword-only: the embedding service is unavailable)" if result.degraded else ""

        if self.nim is None:
            await self._reply(update, f"Sources{note}:\n{citations}")
            return

        prompt = self._prompts.create_rag_prompt(question, result.hits)
        try:
            answer = await self._generate(prompt, rag, trace)
        except Exception as exc:  # noqa: BLE001 - answers are optional, sources are not
            logger.warning("LLM answer failed: %s", exc)
            await self._reply(update, f"The LLM is unavailable right now{note}. Sources that may help:\n{citations}")
            return

        answer = answer.strip()
        text = f"{answer}{note}"
        if citations:
            text += f"\n\nSources:\n{citations}"
        if rag:
            rag.end_request(trace, text, time.time() - started)
        await self._reply(update, text, reply_markup=self._feedback_keyboard(question, text, sources, trace_id))

    async def _search(self, question: str, rag, trace):
        if rag is None:
            return await asyncio.to_thread(self.search.search, [question], 3)
        with rag.trace_search(trace, question, 3) as span:
            started = time.perf_counter()
            result = await asyncio.to_thread(self.search.search, [question], 3)
            urls = [h.get("content_url") for h in result.hits if h.get("content_url")]
            rag.end_search(
                span,
                result.hits,
                urls,
                len(result.hits),
                latency_ms=(time.perf_counter() - started) * 1000,
                result=result,
            )
            return result

    async def _generate(self, prompt: str, rag, trace) -> str:
        if rag is None:
            return await self.nim.generate(prompt)
        model = getattr(self.nim, "model", "default")
        with rag.trace_generation(trace, model, prompt, self._prompts.prompt_version) as generation:
            started = time.perf_counter()
            generated = await self.nim.generate_with_usage(prompt)
            usage = generated.usage()
            usage["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
            rag.end_generation(
                generation,
                generated.text,
                model,
                usage=usage,
                prompt_version=self._prompts.prompt_version,
            )
            return generated.text

    # --------------------------------------------------------------- feedback

    def _feedback_keyboard(
        self, question: str, answer: str, sources: list, trace_id: Optional[str]
    ) -> InlineKeyboardMarkup:
        token = uuid.uuid4().hex[:12]
        if len(self._pending_feedback) >= MAX_PENDING_FEEDBACK:
            self._pending_feedback.pop(next(iter(self._pending_feedback)))
        self._pending_feedback[token] = {
            "question": question,
            "answer": answer,
            "sources": sources,
            "trace_id": trace_id,
        }
        return InlineKeyboardMarkup(
            [[
                InlineKeyboardButton("👍", callback_data=f"fb:{token}:1"),
                InlineKeyboardButton("👎", callback_data=f"fb:{token}:0"),
            ]]
        )

    async def feedback_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Store a thumbs rating locally and, when traced, on its Langfuse trace."""
        query = getattr(update, "callback_query", None)
        if query is None:
            return
        try:
            await query.answer()
        except Exception:  # noqa: BLE001 - the click is still worth recording
            logger.debug("Could not answer Telegram callback")

        parts = (query.data or "").split(":")
        entry = self._pending_feedback.pop(parts[1], None) if len(parts) == 3 and parts[0] == "fb" else None
        if entry is None:
            await self._drop_keyboard(query)
            await self._reply_to_message(query, "This feedback button has expired.")
            return

        score = 1.0 if parts[2] == "1" else 0.0
        try:
            await asyncio.to_thread(
                self.repo.add_feedback,
                score=score,
                trace_id=entry.get("trace_id"),
                question=entry.get("question"),
                answer=entry.get("answer"),
                sources=entry.get("sources"),
                interface="telegram",
            )
        except Exception:  # noqa: BLE001 - never break the chat over a rating
            logger.exception("Could not store Telegram feedback")

        trace_id = entry.get("trace_id")
        if self.tracer is not None and trace_id:
            try:
                await asyncio.to_thread(self.tracer.submit_feedback, trace_id=trace_id, score=score)
            except Exception:  # noqa: BLE001
                logger.warning("Could not send Telegram feedback to Langfuse")

        await self._drop_keyboard(query)
        suffix = " Logged as a failure for the evaluation set." if score <= 0 else ""
        await self._reply_to_message(query, f"Thanks for the feedback.{suffix}")

    @staticmethod
    async def _drop_keyboard(query) -> None:
        try:
            await query.edit_message_reply_markup(reply_markup=None)
        except Exception:  # noqa: BLE001 - the message may be too old to edit
            logger.debug("Could not remove the feedback keyboard")

    @staticmethod
    async def _reply_to_message(query, text: str) -> None:
        message = getattr(query, "message", None)
        if message is not None:
            await message.reply_text(text)

    @staticmethod
    def _domain_arg(context: ContextTypes.DEFAULT_TYPE) -> Optional[str]:
        args = context.args or []
        if not args:
            return None
        return args[0].strip().lower().removeprefix("https://").removeprefix("http://").split("/")[0]

    @staticmethod
    async def _reply(update: Update, text: str, reply_markup=None) -> None:
        message = update.effective_message
        if message is not None:
            await message.reply_text(text, reply_markup=reply_markup)

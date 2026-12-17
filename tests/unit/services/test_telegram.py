"""Telegram bot: owner-only access, source commands, confirmations, Q&A fallback.

No network: handlers are called directly with fake updates; the worker and repository
are fakes. Real Telegram transport and live LLM quality are not tested here.
"""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from src.config import Settings, TelegramSettings
from src.services.ingestion.manager import AddResult
from src.services.nvidia_nim.client import LLMResult
from src.services.search.service import SearchResult
from src.services.telegram.bot import MAX_PENDING_FEEDBACK, TelegramBot
from src.services.telegram.commands import format_jobs, format_outcome, format_sources
from src.services.telegram.factory import make_telegram_service


class Message:
    def __init__(self):
        self.replies = []
        self.reply_kwargs = []
        self.chat = SimpleNamespace(send_action=AsyncMock())

    async def reply_text(self, text, **kwargs):
        self.replies.append(text)
        self.reply_kwargs.append(kwargs)


class Update:
    def __init__(self, user_id, text=""):
        self.effective_user = SimpleNamespace(id=user_id)
        self.message = Message()
        self.message.text = text
        self.effective_message = self.message


def bot_with(owner_user_id=7, repo=None, manager=None, search=None, nim=None, tracer=None):
    return TelegramBot(
        bot_token="t",
        owner_user_id=owner_user_id,
        repo=repo or MagicMock(),
        manager=manager or MagicMock(),
        search=search or MagicMock(),
        nim=nim,
        tracer=tracer,
    )


def context(*args):
    return SimpleNamespace(args=list(args), user_data={})


def source_row(**kw):
    row = {
        "name": "Cerebras",
        "domain": "cerebras.ai",
        "enabled": True,
        "document_count": 12,
        "last_run_at": None,
        "status": "idle",
        "last_error": None,
    }
    row.update(kw)
    return row


# --- owner guard ---------------------------------------------------------------


def test_only_the_configured_owner_is_allowed():
    bot = bot_with(owner_user_id=7)

    assert bot.is_owner(7) is True
    assert bot.is_owner(8) is False
    assert bot.is_owner(None) is False


def test_without_an_owner_everyone_is_refused():
    """Fail closed: an unset owner ID must not mean 'anyone'."""
    bot = bot_with(owner_user_id=0)

    assert bot.is_owner(0) is False
    assert bot.is_owner(123) is False


async def test_a_stranger_is_refused_before_the_handler_runs():
    repo = MagicMock()
    repo.list_sources.return_value = [source_row()]
    bot = bot_with(owner_user_id=7, repo=repo)
    update = Update(user_id=99)

    await bot.guarded(bot.sources_command)(update, context())

    assert update.message.replies == ["Not authorized."]
    repo.list_sources.assert_not_called()


async def test_the_owner_reaches_the_handler():
    repo = MagicMock()
    repo.list_sources.return_value = [source_row()]
    bot = bot_with(owner_user_id=7, repo=repo)
    update = Update(user_id=7)

    await bot.guarded(bot.sources_command)(update, context())

    assert "cerebras.ai" in update.message.replies[0]
    repo.list_sources.assert_called_once()


# --- formatting ----------------------------------------------------------------


def test_sources_format_shows_state_size_run_and_error():
    text = format_sources(
        [
            source_row(),
            source_row(
                name="DeepMind",
                domain="deepmind.google",
                enabled=False,
                document_count=3,
                status="error",
                last_error="embedding deferred: Modal down",
            ),
        ]
    )

    assert "cerebras.ai" in text and "on " in text and "docs=12" in text and "never" in text
    assert "deepmind.google" in text and "off" in text
    assert "embedding deferred" in text


def test_jobs_format_shows_type_status_and_source():
    text = format_jobs(
        [
            {
                "id": "abc12345",
                "type": "ingest_source",
                "status": "running",
                "source_domain": "cerebras.ai",
                "attempts": 1,
                "error": None,
            }
        ]
    )

    assert "ingest_source" in text and "running" in text and "cerebras.ai" in text


def test_outcome_format_reports_counts_and_errors():
    outcome = SimpleNamespace(
        job_id="abc12345", status="failed", counts={"created": 2, "deferred": 1}, error="1 page(s) deferred"
    )

    text = format_outcome(outcome)

    assert "abc12345" in text and "failed" in text
    assert "created=2" in text and "deferred" in text


# --- commands ------------------------------------------------------------------


async def test_sources_command_lists_sources():
    repo = MagicMock()
    repo.list_sources.return_value = [source_row()]
    bot = bot_with(repo=repo)
    update = Update(user_id=7)

    await bot.sources_command(update, context())

    assert "cerebras.ai" in update.message.replies[0]


async def test_list_sources_text_works_too():
    repo = MagicMock()
    repo.list_sources.return_value = [source_row()]
    bot = bot_with(repo=repo)
    update = Update(user_id=7, text="list sources")

    await bot.text_message(update, context())

    assert "cerebras.ai" in update.message.replies[0]


async def test_add_by_url_queues_the_page_and_its_source():
    manager = MagicMock()
    manager.add_by_url.return_value = AddResult("cerebras.ai", queued=True)
    bot = bot_with(manager=manager)
    update = Update(user_id=7)

    await bot.add_command(update, context("https://www.cerebras.ai/blog/post"))

    manager.add_by_url.assert_called_once_with("https://www.cerebras.ai/blog/post")
    reply = update.message.replies[0]
    assert "cerebras.ai" in reply and "queued" in reply.lower()


async def test_add_by_name_shows_the_site_and_waits_for_confirmation():
    manager = MagicMock()
    manager.resolve_name.return_value = "deepmind.google"
    manager.add_domain.return_value = AddResult("deepmind.google", queued=True)
    bot = bot_with(manager=manager)
    update = Update(user_id=7, text="add Google DeepMind")

    await bot.text_message(update, context())

    manager.resolve_name.assert_called_once_with("Google DeepMind")
    manager.add_domain.assert_not_called()
    assert "deepmind.google" in update.message.replies[0]
    assert "yes" in update.message.replies[0].lower()

    confirm = Update(user_id=7, text="yes")
    await bot.text_message(confirm, context())

    manager.add_domain.assert_called_once_with("deepmind.google", "Google DeepMind")
    assert "queued" in confirm.message.replies[0].lower()


async def test_no_cancels_a_pending_add():
    manager = MagicMock()
    manager.resolve_name.return_value = "deepmind.google"
    bot = bot_with(manager=manager)

    await bot.text_message(Update(user_id=7, text="add DeepMind"), context())
    await bot.text_message(Update(user_id=7, text="no"), context())

    manager.add_domain.assert_not_called()


async def test_remove_disables_and_mentions_permanent_delete():
    repo = MagicMock()
    repo.set_source_enabled.return_value = True
    bot = bot_with(repo=repo)
    update = Update(user_id=7)

    await bot.remove_command(update, context("cerebras.ai"))

    repo.set_source_enabled.assert_called_once_with("cerebras.ai", False)
    assert "disabled" in update.message.replies[0].lower()
    assert "/delete cerebras.ai" in update.message.replies[0]


async def test_delete_asks_again_before_removing():
    repo = MagicMock()
    repo.delete_source.return_value = True
    bot = bot_with(repo=repo)

    ask = Update(user_id=7)
    await bot.delete_command(ask, context("cerebras.ai"))
    repo.delete_source.assert_not_called()
    assert "permanently" in ask.message.replies[0].lower()

    confirm = Update(user_id=7, text="yes")
    await bot.text_message(confirm, context())
    repo.delete_source.assert_called_once_with("cerebras.ai")
    assert "deleted" in confirm.message.replies[0].lower()


async def test_enable_turns_a_source_back_on():
    repo = MagicMock()
    repo.set_source_enabled.return_value = True
    bot = bot_with(repo=repo)
    update = Update(user_id=7)

    await bot.enable_command(update, context("cerebras.ai"))

    repo.set_source_enabled.assert_called_once_with("cerebras.ai", True)
    assert "enabled" in update.message.replies[0].lower()


async def test_jobs_command_lists_recent_jobs():
    repo = MagicMock()
    repo.list_jobs.return_value = [
        {
            "id": "abc12345",
            "type": "ingest_source",
            "status": "queued",
            "source_domain": "cerebras.ai",
            "attempts": 0,
            "error": None,
        }
    ]
    bot = bot_with(repo=repo)
    update = Update(user_id=7)

    await bot.jobs_command(update, context())

    assert "ingest_source" in update.message.replies[0]


# --- free-text answers ---------------------------------------------------------


def hit():
    return {
        "id": "c1",
        "chunk_text": "Wafer-scale memory cuts latency.",
        "title": "Scaling inference",
        "source_domain": "cerebras.ai",
        "content_url": "https://cerebras.ai/blog/a",
    }


async def test_a_question_is_answered_with_citations():
    search = MagicMock()
    search.search.return_value = SearchResult(hits=[hit()], degraded=False, confidence="ok")
    nim = MagicMock()
    nim.generate = AsyncMock(return_value="Use wafer-scale memory. [1]")
    bot = bot_with(search=search, nim=nim)
    update = Update(user_id=7, text="How do I cut latency?")

    await bot.text_message(update, context())

    answer = update.message.replies[0]
    assert "Use wafer-scale memory" in answer
    assert "https://cerebras.ai/blog/a" in answer
    # no local cap: the client's configured max_tokens is the budget
    assert nim.generate.call_args.kwargs == {}


async def test_when_the_llm_is_down_the_sources_are_still_returned():
    search = MagicMock()
    search.search.return_value = SearchResult(hits=[hit()], degraded=False, confidence="ok")
    nim = MagicMock()
    nim.generate = AsyncMock(side_effect=RuntimeError("LLM down"))
    bot = bot_with(search=search, nim=nim)
    update = Update(user_id=7, text="How do I cut latency?")

    await bot.text_message(update, context())

    reply = update.message.replies[0]
    assert "https://cerebras.ai/blog/a" in reply
    assert "llm" in reply.lower() or "sources" in reply.lower()


async def test_no_hits_gives_a_clear_message():
    search = MagicMock()
    search.search.return_value = SearchResult(hits=[], degraded=False)
    bot = bot_with(search=search, nim=MagicMock())
    update = Update(user_id=7, text="unknown topic")

    await bot.text_message(update, context())

    assert "no relevant" in update.message.replies[0].lower()


async def test_low_confidence_skips_the_llm_and_citations():
    from src.services.search.service import NO_RELIABLE_ANSWER_TEXT

    search = MagicMock()
    search.search.return_value = SearchResult(hits=[hit()], degraded=False, confidence="low")
    nim = MagicMock()
    nim.generate = AsyncMock(return_value="should not be called")
    bot = bot_with(search=search, nim=nim)
    update = Update(user_id=7, text="weak match")

    await bot.text_message(update, context())

    assert update.message.replies[0] == NO_RELIABLE_ANSWER_TEXT
    nim.generate.assert_not_awaited()


async def test_degraded_bm25_results_are_still_answered():
    search = MagicMock()
    search.search.return_value = SearchResult(hits=[hit()], degraded=True, confidence="unknown")
    nim = MagicMock()
    nim.generate = AsyncMock(return_value="Use wafer-scale memory. [1]")
    bot = bot_with(search=search, nim=nim)
    update = Update(user_id=7, text="latency")

    await bot.text_message(update, context())

    assert "Use wafer-scale memory" in update.message.replies[0]
    assert "keyword-only" in update.message.replies[0]
    nim.generate.assert_awaited_once()


# --- thumbs feedback -----------------------------------------------------------


class FakeSpan:
    def end(self):
        pass

    def update(self, **kwargs):
        pass


class FakeTrace:
    def update(self, **kwargs):
        pass


class FakeTracer:
    """Stands in for the Langfuse client: one fixed trace ID, no network."""

    def __init__(self, trace_id="trace-1"):
        self.trace_id = trace_id
        self.scores = []

    @contextmanager
    def trace_rag_request(self, **kwargs):
        yield FakeTrace()

    def create_span(self, *args, **kwargs):
        return FakeSpan()

    def create_generation(self, *args, **kwargs):
        return FakeSpan()

    def update_span(self, *args, **kwargs):
        pass

    def update_generation(self, *args, **kwargs):
        pass

    def get_trace_id(self):
        return self.trace_id

    def flush(self):
        pass

    def submit_feedback(self, trace_id, score, comment=None):
        self.scores.append((trace_id, score))
        return True


class CallbackQuery:
    def __init__(self, data):
        self.data = data
        self.answered = 0
        self.message = Message()
        self.markup_edits = []

    async def answer(self):
        self.answered += 1

    async def edit_message_reply_markup(self, reply_markup=None):
        self.markup_edits.append(reply_markup)


def callback(data):
    return SimpleNamespace(callback_query=CallbackQuery(data))


def answering_bot(**kwargs):
    search = MagicMock()
    search.search.return_value = SearchResult(hits=[hit()], degraded=False, confidence="ok")
    nim = MagicMock()
    nim.model = "test-model"
    nim.generate = AsyncMock(return_value="Use wafer-scale memory. [1]")
    nim.generate_with_usage = AsyncMock(
        return_value=LLMResult(text="Use wafer-scale memory. [1]", model="test-model")
    )
    return bot_with(search=search, nim=nim, **kwargs)


def thumbs(update):
    return update.message.reply_kwargs[-1]["reply_markup"].inline_keyboard[0]


async def test_an_answer_carries_thumbs_buttons_and_remembers_its_context():
    bot = answering_bot()
    update = Update(user_id=7, text="How do I cut latency?")

    await bot.text_message(update, context())

    buttons = thumbs(update)
    assert [b.text for b in buttons] == ["👍", "👎"]
    token = buttons[0].callback_data.split(":")[1]
    assert buttons[0].callback_data == f"fb:{token}:1"
    assert buttons[1].callback_data == f"fb:{token}:0"
    entry = bot._pending_feedback[token]
    assert entry["question"] == "How do I cut latency?"
    assert entry["answer"].startswith("Use wafer-scale memory")
    assert entry["trace_id"] is None


async def test_a_thumbs_down_is_stored_with_its_question_for_the_eval_set():
    repo = MagicMock()
    bot = answering_bot(repo=repo)
    update = Update(user_id=7, text="How do I cut latency?")
    await bot.text_message(update, context())

    click = callback(thumbs(update)[1].callback_data)
    await bot.feedback_callback(click, context())

    repo.add_feedback.assert_called_once()
    kwargs = repo.add_feedback.call_args.kwargs
    assert kwargs["score"] == 0.0
    assert kwargs["question"] == "How do I cut latency?"
    assert kwargs["answer"].startswith("Use wafer-scale memory")
    assert kwargs["sources"] == ["https://cerebras.ai/blog/a"]
    assert kwargs["interface"] == "telegram"
    assert click.callback_query.answered == 1
    assert click.callback_query.markup_edits == [None]
    assert "failure" in click.callback_query.message.replies[0].lower()


async def test_a_thumbs_up_is_stored_and_thanks_the_owner():
    repo = MagicMock()
    bot = answering_bot(repo=repo)
    update = Update(user_id=7, text="How do I cut latency?")
    await bot.text_message(update, context())

    click = callback(thumbs(update)[0].callback_data)
    await bot.feedback_callback(click, context())

    assert repo.add_feedback.call_args.kwargs["score"] == 1.0
    assert "Thanks" in click.callback_query.message.replies[0]


async def test_a_traced_answer_records_its_trace_id_on_the_trace_and_the_rating():
    tracer = FakeTracer(trace_id="trace-42")
    repo = MagicMock()
    bot = answering_bot(repo=repo, tracer=tracer)
    update = Update(user_id=7, text="How do I cut latency?")

    await bot.text_message(update, context())
    click = callback(thumbs(update)[0].callback_data)
    await bot.feedback_callback(click, context())

    assert bot._pending_feedback == {}
    assert repo.add_feedback.call_args.kwargs["trace_id"] == "trace-42"
    assert tracer.scores == [("trace-42", 1.0)]


async def test_an_expired_button_says_so_and_stores_nothing():
    repo = MagicMock()
    bot = answering_bot(repo=repo)

    click = callback("fb:deadbeef:1")
    await bot.feedback_callback(click, context())

    repo.add_feedback.assert_not_called()
    assert click.callback_query.markup_edits == [None]
    assert "expired" in click.callback_query.message.replies[0].lower()


async def test_a_rating_without_a_question_is_ignored():
    bot = answering_bot()

    await bot.feedback_callback(SimpleNamespace(), context())

    assert bot._pending_feedback == {}


async def test_pending_feedback_is_bounded():
    bot = answering_bot()
    for index in range(MAX_PENDING_FEEDBACK + 5):
        bot._feedback_keyboard(f"q{index}", "a", [], None)

    assert len(bot._pending_feedback) == MAX_PENDING_FEEDBACK


# --- factory -------------------------------------------------------------------


def settings(enabled=True, token="t", owner=7):
    return Settings(telegram=TelegramSettings(enabled=enabled, bot_token=token, owner_user_id=owner))


def test_factory_returns_none_when_disabled():
    assert make_telegram_service(settings(enabled=False), MagicMock(), MagicMock(), MagicMock(), MagicMock()) is None


def test_factory_returns_none_without_a_token():
    assert make_telegram_service(settings(token=""), MagicMock(), MagicMock(), MagicMock(), MagicMock()) is None


def test_factory_builds_the_bot_with_the_owner():
    bot = make_telegram_service(settings(), MagicMock(), MagicMock(), MagicMock(), MagicMock())

    assert bot is not None
    assert bot.bot_token == "t"
    assert bot.is_owner(7) is True

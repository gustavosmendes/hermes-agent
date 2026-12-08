from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.whatsapp.adapter import WhatsAppAdapter
from tests.gateway.test_whatsapp_formatting import _AsyncCM, _make_adapter


class TestWhatsAppNativeFormatting:

    def test_invisible_unicode_prefixes_are_sanitized(self):
        adapter = _make_adapter()

        assert adapter.format_message("\u2060\u202ftext") == " text"


@pytest.mark.asyncio
async def test_send_location_posts_to_bridge_location_endpoint():
    adapter = _make_adapter()
    resp = MagicMock(status=200)
    resp.json = AsyncMock(return_value={"success": True, "messageId": "loc-msg"})
    adapter._http_session.post = MagicMock(return_value=_AsyncCM(resp))

    result = await adapter.send_location(
        "15551234567",
        41.015,
        28.979,
        name="HQ",
        address="Example Street",
    )

    assert result.success
    assert result.message_id == "loc-msg"
    call = adapter._http_session.post.call_args
    assert call.args[0] == "http://127.0.0.1:3000/send-location"
    assert call.kwargs["json"] == {
        "chatId": "15551234567@s.whatsapp.net",
        "latitude": 41.015,
        "longitude": 28.979,
        "name": "HQ",
        "address": "Example Street",
    }


def _run_whatsapp_clarify(adapter, questions, reply_text: str, *, poll_options: list[str] | None = None):
    import asyncio
    import json
    from types import SimpleNamespace
    from unittest.mock import patch

    from approval import clarify_gateway as cm
    from gateway.config import Platform
    from gateway.run_turn_runner import TurnRunner
    from tools.clarify_tool import clarify_tool

    session_key = "wa-poll-test"
    runner = object.__new__(TurnRunner)
    runner._approval_owner = None
    runner._ctx = SimpleNamespace(
        _status_adapter=adapter,
        _status_chat_id="120363414023661691@g.us",
        _status_thread_metadata={},
        session_key=session_key,
        stream_consumer_holder=[None],
        source=SimpleNamespace(platform=Platform.WHATSAPP),
    )

    class _Fut:
        def __init__(self, r):
            self._r = r

        def result(self, timeout=None):
            return self._r

    def _schedule(coro, label):
        res = asyncio.run(coro)
        if getattr(res, "success", False):
            pending = cm.get_pending_for_session(session_key, include_choice_prompts=True)
            if pending is not None:
                cm.attempt_text_response(pending.clarify_id, reply_text, selected_options=poll_options)
        return _Fut(res)

    runner._schedule = _schedule
    runner._close_native_stream_boundary = lambda *a, **k: None
    try:
        with patch("approval.clarify_gateway.get_clarify_timeout", return_value=1.0):
            return json.loads(clarify_tool(questions, callback=runner._clarify_callback_sync))
    finally:
        cm.clear_session(session_key)


def test_clarify_tool_whatsapp_poll_omits_recommended_and_skip_hint():
    adapter = _make_adapter()
    resp = MagicMock(status=200)
    resp.json = AsyncMock(return_value={"success": True, "messageId": "poll-msg"})
    adapter._http_session.post = MagicMock(return_value=_AsyncCM(resp))

    result = _run_whatsapp_clarify(
        adapter,
        [{"question": "Posso gravar a ficha de Maria?", "choices": ["Sim", "Não"]}],
        reply_text="Sim",
        poll_options=["Sim"],
    )

    call = adapter._http_session.post.call_args
    assert call.args[0] == "http://127.0.0.1:3000/send-poll"
    assert call.kwargs["json"] == {
        "chatId": "120363414023661691@g.us",
        "question": "Posso gravar a ficha de Maria?",
        "options": ["Sim", "Não"],
        "selectableCount": 1,
    }
    assert result["outcome"] == "submitted"
    assert result["responses"][0]["user_response"] == "Sim"


def test_clarify_tool_whatsapp_poll_strips_model_recommended_and_keeps_collisions_distinct():
    adapter = _make_adapter()
    resp = MagicMock(status=200)
    resp.json = AsyncMock(return_value={"success": True, "messageId": "poll-msg"})
    adapter._http_session.post = MagicMock(return_value=_AsyncCM(resp))

    result = _run_whatsapp_clarify(
        adapter,
        [{"question": "Confirmar?", "choices": ["Sim (Recommended)", "Não"]}],
        reply_text="Sim",
        poll_options=["Sim"],
    )
    assert adapter._http_session.post.call_args.kwargs["json"]["options"] == ["Sim", "Não"]
    assert result["responses"][0]["user_response"] == "Sim"

    # When stripping would collide with another option, keep both labels distinct.
    result_dup = _run_whatsapp_clarify(
        adapter,
        [{"question": "Escolher?", "choices": ["Sim (Recommended)", "Sim"]}],
        reply_text="Sim",
        poll_options=["Sim"],
    )
    assert adapter._http_session.post.call_args.kwargs["json"]["options"] == ["Sim (Recommended)", "Sim"]
    assert result_dup["responses"][0]["user_response"] == "Sim"


def test_clarify_tool_whatsapp_poll_numeric_and_case_votes_resolve_by_exact_label():
    adapter = _make_adapter()
    resp = MagicMock(status=200)
    resp.json = AsyncMock(return_value={"success": True, "messageId": "poll-msg"})
    adapter._http_session.post = MagicMock(return_value=_AsyncCM(resp))

    # Voting option "2" in ["2", "3"] must resolve to "2", never 1-based index 2 ("3").
    result_num = _run_whatsapp_clarify(
        adapter,
        [{"question": "Quantos dias?", "choices": ["2", "3"]}],
        reply_text="2",
        poll_options=["2"],
    )
    assert adapter._http_session.post.call_args.kwargs["json"]["options"] == ["2", "3"]
    assert result_num["responses"][0]["user_response"] == "2"

    # Voting option "a" in ["A", "a"] strips (Recommended) on "A" and resolves "a" by exact case.
    result_case = _run_whatsapp_clarify(
        adapter,
        [{"question": "Letra?", "choices": ["A", "a"]}],
        reply_text="a",
        poll_options=["a"],
    )
    assert adapter._http_session.post.call_args.kwargs["json"]["options"] == ["A", "a"]
    assert result_case["responses"][0]["user_response"] == "a"


@pytest.mark.asyncio
async def test_gateway_inbound_poll_vote_passes_selected_options_to_clarify():
    from types import SimpleNamespace
    from approval import clarify_gateway as cm
    from gateway.config import Platform
    from gateway.platforms.base import MessageEvent, MessageType
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource

    session_key = "wa-inbound-poll-num"
    entry = cm.register("cid-num", session_key, "Quantos?", ["2 (Recommended)", "3"])
    try:
        runner = object.__new__(GatewayRunner)
        runner._refused_clarify = lambda *_a, **_k: False
        runner._pending_event_audio_paths = lambda *_a, **_k: []
        runner._prepare_clarify_reply_text = AsyncMock(return_value="2")
        runner._delivery_adapter_for = lambda *_a, **_k: None
        source = SessionSource(platform=Platform.WHATSAPP, chat_id="120363414023661691@g.us")
        event = MessageEvent(
            text="2",
            message_type=MessageType.TEXT,
            source=source,
            metadata={"whatsapp_native": {"pollUpdate": {"pollId": "p1", "selectedOptions": ["2"]}}},
        )
        handled = await runner._hm_clarify_reply(event, source, session_key)
        assert handled == ""
        assert entry.response == "2 (Recommended)"
    finally:
        cm.clear_session(session_key)


def test_clarify_tool_whatsapp_poll_failure_fallback_preserves_skip_hint_and_recommended():
    adapter = _make_adapter()
    poll_fail = MagicMock(status=400)
    poll_fail.json = AsyncMock(return_value={"error": "poll rejected"})
    poll_fail.text = AsyncMock(return_value="poll rejected")
    text_ok = MagicMock(status=200)
    text_ok.json = AsyncMock(return_value={"success": True, "messageId": "txt-fb"})
    adapter._http_session.post = MagicMock(side_effect=[_AsyncCM(poll_fail), _AsyncCM(text_ok)])

    result = _run_whatsapp_clarify(
        adapter,
        [{"question": "Posso gravar?", "choices": ["Sim", "Não"]}],
        reply_text="1",
    )

    assert adapter._http_session.post.call_count == 2
    assert adapter._http_session.post.call_args_list[0].args[0] == "http://127.0.0.1:3000/send-poll"
    fb_call = adapter._http_session.post.call_args_list[1]
    assert fb_call.args[0] == "http://127.0.0.1:3000/send"
    msg = fb_call.kwargs["json"]["message"]
    assert "skip" in msg.casefold()
    assert "(Recommended)" in msg
    assert result["outcome"] == "submitted"
    assert result["responses"][0]["user_response"] == "Sim"


def test_clarify_tool_whatsapp_open_ended_keeps_text_prompt_and_skip_hint():
    adapter = _make_adapter()
    resp = MagicMock(status=200)
    resp.json = AsyncMock(return_value={"success": True, "messageId": "txt-msg"})
    adapter._http_session.post = MagicMock(return_value=_AsyncCM(resp))

    result = _run_whatsapp_clarify(
        adapter,
        [{"question": "Qual o endereço novo?"}],
        reply_text="Rua A, 100",
    )

    call = adapter._http_session.post.call_args
    assert call.args[0] == "http://127.0.0.1:3000/send"
    assert "skip" in call.kwargs["json"]["message"].casefold()
    assert result["outcome"] == "submitted"
    assert result["responses"][0]["user_response"] == "Rua A, 100"


@pytest.mark.asyncio
async def test_gateway_inbound_batched_poll_vote_plus_correction_is_not_swallowed():
    from approval import clarify_gateway as cm
    from gateway.config import Platform
    from gateway.platforms.base import MessageEvent, MessageType
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource

    session_key = "wa-inbound-poll-batch"
    entry = cm.register("cid-batch", session_key, "Gravar?", ["Sim (Recommended)", "Não"])
    cm.set_poll_id("cid-batch", "poll-current")
    try:
        runner = object.__new__(GatewayRunner)
        runner._refused_clarify = lambda *_a, **_k: False
        runner._pending_event_audio_paths = lambda *_a, **_k: []
        runner._prepare_clarify_reply_text = AsyncMock(return_value="Sim\nEspere, preciso corrigir")
        runner._delivery_adapter_for = lambda *_a, **_k: None
        runner._current_session_run_generation = lambda *_a: 1
        runner._release_pending_clarify = AsyncMock(return_value=False)
        source = SessionSource(platform=Platform.WHATSAPP, chat_id="120363414023661691@g.us")
        event = MessageEvent(
            text="Sim\nEspere, preciso corrigir",
            message_type=MessageType.TEXT,
            source=source,
            metadata={"whatsapp_native": {"pollUpdate": {"pollId": "poll-current", "selectedOptions": ["Sim"]}}},
        )
        handled = await runner._hm_clarify_reply(event, source, session_key)
        assert handled is None
        assert entry.response is None
    finally:
        cm.clear_session(session_key)


@pytest.mark.asyncio
async def test_gateway_inbound_vote_on_older_poll_does_not_settle_active_clarify():
    from approval import clarify_gateway as cm
    from gateway.config import Platform
    from gateway.platforms.base import MessageEvent, MessageType
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource

    session_key = "wa-inbound-old-poll"
    entry = cm.register("cid-new", session_key, "Gravar?", ["Sim (Recommended)", "Não"])
    cm.set_poll_id("cid-new", "poll-new")
    try:
        runner = object.__new__(GatewayRunner)
        runner._refused_clarify = lambda *_a, **_k: False
        runner._pending_event_audio_paths = lambda *_a, **_k: []
        runner._prepare_clarify_reply_text = AsyncMock(return_value="Não")
        runner._delivery_adapter_for = lambda *_a, **_k: None
        source = SessionSource(platform=Platform.WHATSAPP, chat_id="120363414023661691@g.us")
        event = MessageEvent(
            text="Não",
            message_type=MessageType.TEXT,
            source=source,
            metadata={"whatsapp_native": {"pollUpdate": {"pollId": "poll-old", "selectedOptions": ["Não"]}}},
        )
        handled = await runner._hm_clarify_reply(event, source, session_key)
        assert handled is None
        assert entry.response is None
    finally:
        cm.clear_session(session_key)

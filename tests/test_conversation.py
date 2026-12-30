"""Tests for the conversation agent (no network, no running Home Assistant)."""

import copy
import unittest
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock, patch

import voluptuous as vol
import httpx
from openai import APIConnectionError, BadRequestError
from openai.types.chat import ChatCompletion
from custom_components.extended_openai_conversation import conversation as C
from homeassistant.components.conversation import ConversationInput
from homeassistant.core import Context

FUNCS = """
- spec: {name: execute_service, description: d, parameters: {type: object, properties: {}}}
  function: {type: native, name: execute_service}
"""


def reply(content=None, tools=None, finish=None, **extra):
    msg = {"role": "assistant", "content": content, **extra}
    if tools:
        msg["tool_calls"] = [
            {"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": a}}
            for i, (n, a) in enumerate(tools)
        ]
    fin = finish or ("tool_calls" if tools else "stop")
    return ChatCompletion.construct(
        id="x", created=0, model="m", object="chat.completion", usage=None,
        choices=[_choice(msg, fin)],
    )


def _choice(msg, fin):
    from openai.types.chat.chat_completion import Choice
    from openai._models import construct_type
    return construct_type(type_=Choice, value={"index": 0, "finish_reason": fin, "message": msg})


BAD = lambda: reply(None, finish="error", reasoning="thinking")
CALL = '{"list":[{"domain":"switch","service":"turn_on","service_data":{"entity_id":"switch.a"}}]}'


class Base(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.hass = MagicMock()
        self.hass.states.get.side_effect = lambda e: NS(state="on") if e == "switch.a" else None
        self.hass.services.async_call = AsyncMock()
        self.hass.services.has_service.return_value = True
        self.sent = []
        self.answers = []

        async def create(**kw):
            self.sent.append(copy.deepcopy(kw))
            a = self.answers.pop(0)
            if isinstance(a, Exception):
                raise a
            return a

        client = NS(chat=NS(completions=NS(create=create)))
        sub = NS(data={"functions": FUNCS, "max_function_calls_per_conversation": 3, "chat_model": "m"}, subentry_id="s", title="t")
        self.agent = C.ExtendedOpenAIAgentEntity(self.hass, NS(runtime_data=client), sub)
        self.agent.get_exposed_entities = lambda: [{"entity_id": "switch.a", "name": "A", "state": "on", "aliases": []}]
        self.n = 0

        def system(raw, exposed, ui):
            self.n += 1
            return f"system {self.n}"
        self.agent._async_generate_prompt = system
        self.cleanups = []
        self.session_kw = []

    async def say(self, text, lang="sk"):
        ui = ConversationInput(text=text, context=Context(), conversation_id="conv", device_id=None,
                               satellite_id=None, language=lang, agent_id="a")
        session = MagicMock(conversation_id="conv")
        session.async_on_cleanup = self.cleanups.append
        cm = lambda v: MagicMock(__enter__=lambda s: v, __exit__=lambda s, *a: False)
        with patch.object(C, "async_get_chat_session", lambda *a, **k: (self.session_kw.append(k), cm(session))[1]), \
             patch.object(C, "async_get_chat_log", lambda *a: cm(NS(conversation_id="conv"))):
            return await self.agent.async_process(ui)

    def speech(self, r):
        return r.response.speech["plain"]["speech"]


class Tests(Base):
    async def chat(self, n):
        for i in range(n):
            self.answers = [reply(f"answer {i}")]
            await self.say(f"question {i}")
        self.sent.clear()

    async def test_bad_answer_never_yields_none_speech(self):
        self.answers = [BAD() for _ in range(9)]
        r = await self.say("x")
        self.assertIsInstance(self.speech(r), str)
        self.assertTrue(self.speech(r).strip())
        self.assertIn("Skús", self.speech(r))
        self.assertFalse(r.continue_conversation)
        self.assertLessEqual(len(self.sent), 3)

    async def test_bad_answer_recovers_with_shorter_history(self):
        await self.chat(8)
        self.answers = [BAD(), reply("ok")]
        r = await self.say("zapni")
        self.assertEqual(self.speech(r), "ok")
        self.assertEqual(len(self.sent[0]["messages"]), 1 + 16 + 1)
        m = self.sent[1]["messages"]
        self.assertEqual(m[0]["role"], "system")
        self.assertEqual([x["content"] for x in m[1:]], ["question 6", "answer 6", "question 7", "answer 7", "zapni"])
        # the short history that worked is the one kept
        self.answers = [reply("ok2")]
        await self.say("dalej")
        self.assertEqual(len(self.sent[-1]["messages"]), 1 + 6 + 1)

    async def test_third_attempt_sends_only_current_turn(self):
        await self.chat(8)
        self.answers = [BAD(), BAD(), reply("ok")]
        self.assertEqual(self.speech(await self.say("zapni")), "ok")
        self.assertEqual([x["role"] for x in self.sent[2]["messages"]], ["system", "user"])

    async def test_failed_turn_leaves_history_clean(self):
        await self.chat(1)
        self.answers = [BAD(), BAD(), BAD()]
        await self.say("bad one")
        self.answers = [APIConnectionError(request=MagicMock())]
        await self.say("net down")
        self.answers = [reply("ok")]
        await self.say("good")
        self.assertEqual([x["content"] for x in self.sent[-1]["messages"][1:]], ["question 0", "answer 0", "good"])

    async def test_recovery_keeps_tool_results_of_current_turn(self):
        await self.chat(8)
        self.answers = [reply(tools=[("execute_service", CALL)]), BAD(), BAD(), reply("zapnute")]
        self.assertEqual(self.speech(await self.say("zapni")), "zapnute")
        self.assertEqual([x["role"] for x in self.sent[3]["messages"]], ["system", "user", "assistant", "tool"])
        self.assertEqual(self.hass.services.async_call.await_count, 1)

    async def test_failure_after_action_does_not_say_try_again(self):
        self.answers = [reply(tools=[("execute_service", CALL)]), BAD(), BAD(), BAD()]
        s = self.speech(await self.say("zapni"))
        self.assertIn("Skontroluj", s)
        self.assertNotIn("Skús", s)

    async def test_response_without_choices(self):
        empty = ChatCompletion.construct(id="x", choices=None, created=0, model="m", object="chat.completion", usage=None)
        self.answers = [empty, reply("ok")]
        self.assertEqual(self.speech(await self.say("x")), "ok")

    async def test_tool_error_is_returned_to_model(self):
        wrong = CALL.replace("switch.a", "switch.nope")
        self.answers = [reply(tools=[("execute_service", wrong)]), reply("nenasiel som")]
        self.assertEqual(self.speech(await self.say("x")), "nenasiel som")
        self.assertIn("switch.nope", self.sent[1]["messages"][-1]["content"])

    async def test_invalid_service_data_is_returned_to_model(self):
        self.hass.services.async_call.side_effect = vol.Invalid("bad brightness")
        self.answers = [reply(tools=[("execute_service", CALL)]), reply("zly parameter")]
        self.assertEqual(self.speech(await self.say("x")), "zly parameter")
        self.assertIn("bad brightness", self.sent[1]["messages"][-1]["content"])

    async def test_unknown_function_and_broken_json(self):
        self.answers = [reply(tools=[("nope", "{}"), ("execute_service", '{"list": [')]), reply("ok")]
        self.assertEqual(self.speech(await self.say("x")), "ok")
        m = self.sent[1]["messages"]
        self.assertEqual([x["role"] for x in m[-2:]], ["tool", "tool"])
        self.assertEqual(m[-3]["tool_calls"][1]["function"]["arguments"], "{}")
        self.hass.services.async_call.assert_not_awaited()

    async def test_tool_loop_is_bounded(self):
        self.answers = [reply(tools=[("execute_service", CALL)]) for _ in range(30)]
        r = await self.say("x")
        self.assertTrue(self.speech(r))
        self.assertEqual(self.hass.services.async_call.await_count, 3)
        self.assertLessEqual(len(self.sent), 6)

    async def test_system_prompt_is_fresh_every_turn(self):
        await self.chat(2)
        self.answers = [reply("ok")]
        await self.say("x")
        m = self.sent[0]["messages"]
        self.assertEqual(m[0]["content"], "system 3")
        self.assertEqual(sum(x["role"] == "system" for x in m), 1)

    async def test_history_dropped_with_session(self):
        await self.chat(2)
        self.assertIn("conv", self.agent.history)
        self.assertEqual(len(self.cleanups), 1)
        self.cleanups[0]()
        self.assertNotIn("conv", self.agent.history)

    async def test_request_has_timeout(self):
        self.answers = [reply("ok")]
        await self.say("x")
        self.assertLessEqual(self.sent[0]["timeout"], 60)

    async def test_api_error_is_spoken_in_slovak(self):
        self.answers = [APIConnectionError(request=MagicMock())]
        s = self.speech(await self.say("x"))
        self.assertNotIn("OpenAI", s)
        self.assertIn("spoji", s)
        self.answers = [APIConnectionError(request=MagicMock())]
        self.assertIn("connect", self.speech(await self.say("x", "en")))

    async def test_session_gets_context(self):
        self.answers = [reply("ok")]
        await self.say("x")
        self.assertIsInstance(self.session_kw[0].get("context"), Context)

    async def test_token_limit_is_spoken(self):
        cut = reply("cut", finish="length")
        self.answers = [cut]
        self.assertIn("Skús", self.speech(await self.say("x")))

    async def test_normal_answers_unchanged(self):
        self.answers = [reply(tools=[("execute_service", CALL)], reasoning_details=[{"type": "reasoning.encrypted", "data": "z"}]), reply("Mam pokracovat?")]
        r = await self.say("zapni")
        self.assertTrue(r.continue_conversation)
        self.assertEqual(self.sent[1]["messages"][2]["reasoning_details"], [{"type": "reasoning.encrypted", "data": "z"}])
        self.assertEqual(self.hass.services.async_call.await_args.kwargs["service_data"], {"entity_id": ["switch.a"]})

    def refuse(self, param, message):
        body = {"message": message, "param": param}
        response = httpx.Response(400, request=httpx.Request("POST", "http://x"))
        return BadRequestError(message, response=response, body=body)

    async def test_refused_parameter_is_left_out(self):
        self.answers = [
            self.refuse("temperature", "Unsupported value: 'temperature'"),
            self.refuse("max_tokens", "Unsupported parameter: 'max_tokens'"),
            reply("ok"),
        ]
        self.assertEqual(self.speech(await self.say("x")), "ok")
        self.assertIn("temperature", self.sent[0])
        self.assertNotIn("temperature", self.sent[2])
        self.assertNotIn("max_tokens", self.sent[2])
        self.assertEqual(
            self.sent[2]["max_completion_tokens"], self.sent[0]["max_tokens"]
        )
        # remembered, so the next sentence does not pay for it again
        self.sent.clear()
        self.answers = [reply("ok")]
        await self.say("y")
        self.assertEqual(len(self.sent), 1)
        self.assertNotIn("temperature", self.sent[0])

    async def test_refused_parameter_named_only_in_the_message(self):
        text = "`temperature` and `top_p` cannot both be specified for this model"
        self.answers = [self.refuse(None, text), reply("ok")]
        self.assertEqual(self.speech(await self.say("x")), "ok")
        self.assertNotIn("top_p", self.sent[1])
        self.assertIn("temperature", self.sent[1])

    async def test_other_bad_request_is_not_repeated(self):
        self.answers = [self.refuse(None, "model does not exist")]
        self.assertIn("spoji", self.speech(await self.say("x")))
        self.assertEqual(len(self.sent), 1)

    async def test_too_many_tokens_is_not_taken_for_a_refused_parameter(self):
        self.answers = [self.refuse(None, "'max_tokens' is above the limit of 1024")]
        await self.say("x")
        self.assertEqual(len(self.sent), 1)

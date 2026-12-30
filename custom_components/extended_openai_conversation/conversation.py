"""Extended OpenAI Conversation agent entity."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Literal

from openai._exceptions import BadRequestError, OpenAIError

# Loaded lazily by the client otherwise, which blocks the event loop on first use
import openai.resources.chat.chat  # noqa: F401
from openai.types.chat.chat_completion import ChatCompletion, Choice
from openai.types.chat.chat_completion_message import ChatCompletionMessage

from homeassistant.components import conversation
from homeassistant.components.conversation import (
    ChatLog,
    ConversationEntity,
    ConversationEntityFeature,
    ConversationInput,
    ConversationResult,
    async_get_chat_log,
)
from homeassistant.components.homeassistant.exposed_entities import async_should_expose
from homeassistant.config_entries import ConfigSubentry
from homeassistant.const import ATTR_NAME, MATCH_ALL
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError, TemplateError
from homeassistant.helpers import (
    device_registry as dr,
    entity_registry as er,
    intent,
    template,
)
from homeassistant.helpers.chat_session import async_get_chat_session
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import ExtendedOpenAIConfigEntry
from .const import (
    CONF_ATTACH_USERNAME,
    CONF_CHAT_MODEL,
    CONF_CONTEXT_THRESHOLD,
    CONF_CONTEXT_TRUNCATE_STRATEGY,
    CONF_FUNCTIONS,
    CONF_MAX_FUNCTION_CALLS_PER_CONVERSATION,
    CONF_MAX_TOKENS,
    CONF_PROMPT,
    CONF_TEMPERATURE,
    CONF_TOP_P,
    CONF_USE_TOOLS,
    DEFAULT_ATTACH_USERNAME,
    DEFAULT_CHAT_MODEL,
    DEFAULT_CONTEXT_THRESHOLD,
    DEFAULT_CONTEXT_TRUNCATE_STRATEGY,
    DEFAULT_MAX_FUNCTION_CALLS_PER_CONVERSATION,
    DEFAULT_MAX_TOKENS,
    DEFAULT_PROMPT,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    DEFAULT_USE_TOOLS,
    DOMAIN,
    EVENT_CONVERSATION_FINISHED,
)
from .exceptions import (
    FunctionNotFound,
    ParseArgumentsFailed,
    TokenLengthExceededError,
    UnusableResponseError,
)
from .helpers import get_function_executor, load_functions

_LOGGER = logging.getLogger(__name__)

REQUEST_TIMEOUT = 30
# Earlier exchanges kept when the model fails on the whole conversation
RECOVERY_EXCHANGES = 2

# Spoken instead of the technical error, which goes to the log
# Models differ in which of these they accept. `top_p` is first because some
# models refuse it only together with `temperature`.
OPTIONAL_PARAMS = ("top_p", "temperature", "max_tokens")

ERROR_SPEECH = {
    "sk": {
        "connection": "Nepodarilo sa spojiť s jazykovým modelom.",
        "failed": "Nepodarilo sa mi odpovedať. Skús to znova.",
        "failed_after_action": "Odpoveď sa nepodarila. Skontroluj, či sa príkaz vykonal.",
    },
    "en": {
        "connection": "I could not connect to the language model.",
        "failed": "I could not answer. Please try again.",
        "failed_after_action": "The answer failed. Please check if the command was carried out.",
    },
}


def _refused_param(err: BadRequestError, sent: dict[str, Any]) -> str | None:
    """Return the parameter to leave out, None when that would not help."""
    if err.param in OPTIONAL_PARAMS:
        return err.param if err.param in sent else None
    # Not every provider names the parameter in a field of its own
    named = set(re.findall(r"[`'\"](\w+)[`'\"]", str(err)))
    if "max_completion_tokens" not in named:
        named.discard("max_tokens")  # refused for its size, not for its name
    return next((p for p in OPTIONAL_PARAMS if p in sent and p in named), None)


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: ExtendedOpenAIConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up the OpenAI Conversation entities."""
    for subentry in config_entry.subentries.values():
        if subentry.subentry_type != "conversation":
            continue

        async_add_entities(
            [ExtendedOpenAIAgentEntity(hass, config_entry, subentry)],
            config_subentry_id=subentry.subentry_id,
        )


class ExtendedOpenAIAgentEntity(
    ConversationEntity, conversation.AbstractConversationAgent
):
    """OpenAI conversation agent."""

    _attr_has_entity_name = True
    _attr_name = None
    _attr_supported_features = ConversationEntityFeature.CONTROL

    def __init__(
        self,
        hass: HomeAssistant,
        entry: ExtendedOpenAIConfigEntry,
        subentry: ConfigSubentry,
    ) -> None:
        """Initialize the agent."""
        self.hass = hass
        self.entry = entry
        self.subentry = subentry
        self.history: dict[str, list[dict]] = {}
        self._cleanup_registered: set[str] = set()
        self._refused_params: set[str] = set()

        self.options = subentry.data
        self._attr_unique_id = subentry.subentry_id

        self._attr_device_info = dr.DeviceInfo(
            identifiers={(DOMAIN, subentry.subentry_id)},
            name=subentry.title,
            manufacturer="OpenAI",
            model=self.options.get(CONF_CHAT_MODEL, DEFAULT_CHAT_MODEL),
            entry_type=dr.DeviceEntryType.SERVICE,
        )
        self.client = entry.runtime_data

    @property
    def supported_languages(self) -> list[str] | Literal["*"]:
        """Return a list of supported languages."""
        return MATCH_ALL

    async def async_process(self, user_input: ConversationInput) -> ConversationResult:
        """Process a sentence."""
        with (
            async_get_chat_session(
                self.hass, user_input.conversation_id, context=user_input.context
            ) as session,
            async_get_chat_log(self.hass, session, user_input) as chat_log,
        ):
            result = await self._async_handle_message(user_input, chat_log)
            conversation_id = chat_log.conversation_id
            if (
                conversation_id in self.history
                and conversation_id not in self._cleanup_registered
            ):
                self._cleanup_registered.add(conversation_id)
                session.async_on_cleanup(lambda: self._forget(conversation_id))
            return result

    def _forget(self, conversation_id: str) -> None:
        """Drop the history of a conversation that has ended."""
        self.history.pop(conversation_id, None)
        self._cleanup_registered.discard(conversation_id)

    def _error_result(
        self, user_input: ConversationInput, conversation_id: str, key: str
    ) -> ConversationResult:
        """Return a short spoken error."""
        language = (user_input.language or "en").split("-")[0].lower()
        intent_response = intent.IntentResponse(language=user_input.language)
        intent_response.async_set_error(
            intent.IntentResponseErrorCode.UNKNOWN,
            ERROR_SPEECH.get(language, ERROR_SPEECH["en"])[key],
        )
        return ConversationResult(
            response=intent_response, conversation_id=conversation_id
        )

    async def _async_handle_message(
        self,
        user_input: ConversationInput,
        chat_log: ChatLog,
    ) -> ConversationResult:
        """Call the API."""
        exposed_entities = self.get_exposed_entities()

        conversation_id = chat_log.conversation_id
        user_input.conversation_id = conversation_id
        # The prompt holds the device states, so it has to be rendered every turn
        try:
            system_message = self._generate_system_message(exposed_entities, user_input)
        except TemplateError as err:
            _LOGGER.error("Error rendering prompt: %s", err)
            intent_response = intent.IntentResponse(language=user_input.language)
            intent_response.async_set_error(
                intent.IntentResponseErrorCode.UNKNOWN,
                f"Sorry, I had a problem with my template: {err}",
            )
            return conversation.ConversationResult(
                response=intent_response, conversation_id=conversation_id
            )
        # Work on a copy, a failed turn must not stay in the history
        messages = [system_message, *self.history.get(conversation_id, [])[1:]]
        user_message = {"role": "user", "content": user_input.text}
        if self.options.get(CONF_ATTACH_USERNAME, DEFAULT_ATTACH_USERNAME):
            user = user_input.context.user_id
            if user is not None:
                user_message[ATTR_NAME] = user

        messages.append(user_message)

        try:
            query_response = await self.query(user_input, messages, exposed_entities, 0)
        except OpenAIError as err:
            _LOGGER.error("Request to the language model failed: %s", err)
            return self._error_result(
                user_input,
                conversation_id,
                "failed_after_action" if _has_tool_result(messages) else "connection",
            )
        except HomeAssistantError as err:
            _LOGGER.error("Conversation failed: %s", err, exc_info=err)
            return self._error_result(
                user_input,
                conversation_id,
                "failed_after_action" if _has_tool_result(messages) else "failed",
            )

        msg = query_response.message.model_dump(exclude_none=True)
        # Tool calls that were not run would need a result in the next request
        msg.pop("tool_calls", None)
        messages.append(msg)
        self.history[conversation_id] = messages

        self.hass.bus.async_fire(
            EVENT_CONVERSATION_FINISHED,
            {
                "response": query_response.response.model_dump(),
                "user_input": user_input,
                "messages": messages,
                "agent_id": self.subentry.subentry_id,
            },
        )

        intent_response = intent.IntentResponse(language=user_input.language)
        intent_response.async_set_speech(query_response.message.content or "")

        # Detect if LLM is asking a follow-up question to enable continued conversation
        response_text = query_response.message.content or ""
        should_continue = response_text.rstrip().endswith("?") or any(
            phrase in response_text.lower()
            for phrase in [
                "which one",
                "would you like",
                "do you want",
                "would you prefer",
                "which do you",
                "what would you",
                "shall i",
                "should i",
                "choose from",
                "select from",
                "pick from",
            ]
        )

        return conversation.ConversationResult(
            response=intent_response,
            conversation_id=conversation_id,
            continue_conversation=should_continue,
        )

    def _generate_system_message(
        self, exposed_entities, user_input: conversation.ConversationInput
    ):
        raw_prompt = self.options.get(CONF_PROMPT, DEFAULT_PROMPT)
        prompt = self._async_generate_prompt(raw_prompt, exposed_entities, user_input)
        return {"role": "system", "content": prompt}

    def _async_generate_prompt(
        self,
        raw_prompt: str,
        exposed_entities,
        user_input: conversation.ConversationInput,
    ) -> str:
        """Generate a prompt for the user."""
        return template.Template(raw_prompt, self.hass).async_render(
            {
                "ha_name": self.hass.config.location_name,
                "exposed_entities": exposed_entities,
                "current_device_id": user_input.device_id,
            },
            parse_result=False,
        )

    def get_exposed_entities(self):
        states = [
            state
            for state in self.hass.states.async_all()
            if async_should_expose(self.hass, conversation.DOMAIN, state.entity_id)
        ]
        entity_registry = er.async_get(self.hass)
        exposed_entities = []
        for state in states:
            entity_id = state.entity_id
            entity = entity_registry.async_get(entity_id)

            aliases = []
            if entity and entity.aliases:
                aliases = entity.aliases

            exposed_entities.append(
                {
                    "entity_id": entity_id,
                    "name": state.name,
                    "state": self.hass.states.get(entity_id).state,
                    "aliases": aliases,
                }
            )
        return exposed_entities

    def get_functions(self):
        """Return the configured functions."""
        return load_functions(self.options.get(CONF_FUNCTIONS))

    async def truncate_message_history(
        self, messages, exposed_entities, user_input: conversation.ConversationInput
    ):
        """Truncate message history."""
        strategy = self.options.get(
            CONF_CONTEXT_TRUNCATE_STRATEGY, DEFAULT_CONTEXT_TRUNCATE_STRATEGY
        )

        if strategy == "clear":
            last_user_message_index = None
            for i in reversed(range(len(messages))):
                if messages[i]["role"] == "user":
                    last_user_message_index = i
                    break

            if last_user_message_index is not None:
                del messages[1:last_user_message_index]
                # refresh system prompt when all messages are deleted
                messages[0] = self._generate_system_message(
                    exposed_entities, user_input
                )

    async def query(
        self,
        user_input: conversation.ConversationInput,
        messages,
        exposed_entities,
        n_requests,
    ) -> OpenAIQueryResponse:
        """Process a sentence."""
        model = self.options.get(CONF_CHAT_MODEL, DEFAULT_CHAT_MODEL)
        max_tokens = self.options.get(CONF_MAX_TOKENS, DEFAULT_MAX_TOKENS)
        top_p = self.options.get(CONF_TOP_P, DEFAULT_TOP_P)
        temperature = self.options.get(CONF_TEMPERATURE, DEFAULT_TEMPERATURE)
        use_tools = self.options.get(CONF_USE_TOOLS, DEFAULT_USE_TOOLS)
        context_threshold = self.options.get(
            CONF_CONTEXT_THRESHOLD, DEFAULT_CONTEXT_THRESHOLD
        )
        functions = list(map(lambda s: s["spec"], self.get_functions()))
        function_call = "auto"
        if n_requests >= self.options.get(
            CONF_MAX_FUNCTION_CALLS_PER_CONVERSATION,
            DEFAULT_MAX_FUNCTION_CALLS_PER_CONVERSATION,
        ):
            function_call = "none"

        tool_kwargs = {"functions": functions, "function_call": function_call}
        if use_tools:
            tool_kwargs = {
                "tools": [{"type": "function", "function": func} for func in functions],
                "tool_choice": function_call,
            }

        if len(functions) == 0:
            tool_kwargs = {}

        # Determine which token parameter to use based on model
        # Newer models (gpt-4o, gpt-5, o1, o3, etc.) require max_completion_tokens
        model_lower = model.lower()
        use_new_token_param = any(
            model_lower.startswith(prefix) or f"-{prefix}" in model_lower
            for prefix in ("gpt-4o", "gpt-5", "o1", "o3", "o4")
        )
        token_kwargs = {"max_completion_tokens": max_tokens} if use_new_token_param else {"max_tokens": max_tokens}

        allow_tools = function_call != "none"
        response = await self._request(
            messages,
            allow_tools,
            model=model,
            top_p=top_p,
            temperature=temperature,
            user=user_input.conversation_id,
            **token_kwargs,
            **tool_kwargs,
        )

        if response.usage and response.usage.total_tokens > context_threshold:
            await self.truncate_message_history(messages, exposed_entities, user_input)

        choice: Choice = response.choices[0]
        message = choice.message

        if allow_tools and message.function_call is not None:
            return await self.execute_function_call(
                user_input, messages, message, exposed_entities, n_requests + 1
            )
        # Some OpenAI servers returns tool_calls=[] on normal "stop" completions.
        # Only enter tool execution when tool_calls is present AND non-empty.
        if allow_tools and message.tool_calls and choice.finish_reason != "length":
            return await self.execute_tool_calls(
                user_input, messages, message, exposed_entities, n_requests + 1
            )
        if choice.finish_reason == "length":
            raise TokenLengthExceededError(
                response.usage.completion_tokens if response.usage else max_tokens
            )

        return OpenAIQueryResponse(response=response, message=message)

    async def _request(
        self, messages: list[dict], allow_tools: bool, **kwargs: Any
    ) -> ChatCompletion:
        """Ask the model, with less history each time it gives no usable answer.

        Some models keep failing on one particular conversation, so sending the
        same messages again does not help. The history that worked is kept.
        """
        reason = None
        for attempt in _recovery_attempts(messages):
            _LOGGER.info("Prompt for %s: %s", kwargs["model"], json.dumps(attempt))
            response = await self._create(attempt, kwargs)
            _LOGGER.info(
                "Response %s", json.dumps(response.model_dump(exclude_none=True))
            )
            reason = _unusable_reason(response, allow_tools)
            if reason is None:
                messages[:] = attempt
                return response
            _LOGGER.warning(
                "No usable answer from %s (%s), %s messages sent",
                kwargs["model"],
                reason,
                len(attempt),
            )
        raise UnusableResponseError(reason)

    async def _create(
        self, messages: list[dict], kwargs: dict[str, Any]
    ) -> ChatCompletion:
        """Send a request, without the parameters this model does not accept."""
        while True:
            accepted = {
                key: value
                for key, value in kwargs.items()
                if key not in self._refused_params
            }
            if "max_tokens" in kwargs and "max_tokens" in self._refused_params:
                accepted["max_completion_tokens"] = kwargs["max_tokens"]
            try:
                return await self.client.chat.completions.create(
                    messages=messages, timeout=REQUEST_TIMEOUT, **accepted
                )
            except BadRequestError as err:
                refused = _refused_param(err, accepted)
                if refused is None:
                    raise
                _LOGGER.warning(
                    "%s does not accept `%s`, leaving it out: %s",
                    kwargs["model"],
                    refused,
                    err,
                )
                self._refused_params.add(refused)

    async def execute_function_call(
        self,
        user_input: conversation.ConversationInput,
        messages,
        message: ChatCompletionMessage,
        exposed_entities,
        n_requests,
    ) -> OpenAIQueryResponse:
        function_name = message.function_call.name
        function = next(
            (s for s in self.get_functions() if s["spec"]["name"] == function_name),
            None,
        )
        if function is not None:
            return await self.execute_function(
                user_input,
                messages,
                message,
                exposed_entities,
                n_requests,
                function,
            )
        raise FunctionNotFound(function_name)

    async def execute_function(
        self,
        user_input: conversation.ConversationInput,
        messages,
        message: ChatCompletionMessage,
        exposed_entities,
        n_requests,
        functionSpec,
    ) -> OpenAIQueryResponse:
        function = functionSpec["function"]
        function_executor = get_function_executor(function["type"])

        try:
            arguments = json.loads(message.function_call.arguments)
        except json.decoder.JSONDecodeError as err:
            raise ParseArgumentsFailed(message.function_call.arguments) from err

        if self.should_run_in_background(arguments):
            # create a delayed function and execute in background
            function_executor = get_function_executor("composite")
            self.entry.async_create_task(
                self.hass,
                function_executor.execute(
                    self.hass,
                    self.get_delayed_function(function, arguments),
                    arguments,
                    user_input,
                    exposed_entities,
                ),
            )
            result = "Scheduled"
        else:
            result = await function_executor.execute(
                self.hass, function, arguments, user_input, exposed_entities
            )

        messages.append(
            {
                "role": "function",
                "name": message.function_call.name,
                "content": str(result),
            }
        )
        return await self.query(user_input, messages, exposed_entities, n_requests)

    async def execute_tool_calls(
        self,
        user_input: conversation.ConversationInput,
        messages,
        message: ChatCompletionMessage,
        exposed_entities,
        n_requests,
    ) -> OpenAIQueryResponse:
        dumped = message.model_dump(exclude_none=True)
        messages.append(dumped)
        for index, tool in enumerate(message.tool_calls):
            function_name = tool.function.name
            function = next(
                (s for s in self.get_functions() if s["spec"]["name"] == function_name),
                None,
            )
            # Tell the model what went wrong, so it can correct itself or explain it
            try:
                if function is None:
                    raise FunctionNotFound(function_name)
                result = await self.execute_tool_function(
                    user_input,
                    tool,
                    exposed_entities,
                    function,
                )
            except ParseArgumentsFailed as err:
                _LOGGER.warning("Function %s failed: %s", function_name, err)
                # Providers reject a history with broken JSON in it
                dumped["tool_calls"][index]["function"]["arguments"] = "{}"
                result = {"error": str(err)}
            except HomeAssistantError as err:
                _LOGGER.warning("Function %s failed: %s", function_name, err)
                result = {"error": str(err)}
            except Exception as err:  # noqa: BLE001
                _LOGGER.exception("Function %s failed", function_name)
                result = {"error": f"{type(err).__name__}: {err}"}

            messages.append(
                {
                    "tool_call_id": tool.id,
                    "role": "tool",
                    "name": function_name,
                    "content": str(result),
                }
            )
        return await self.query(user_input, messages, exposed_entities, n_requests)

    async def execute_tool_function(
        self,
        user_input: conversation.ConversationInput,
        tool,
        exposed_entities,
        functionSpec,
    ) -> Any:
        function = functionSpec["function"]
        function_executor = get_function_executor(function["type"])

        try:
            arguments = json.loads(tool.function.arguments)
        except json.decoder.JSONDecodeError as err:
            raise ParseArgumentsFailed(tool.function.arguments) from err

        if self.should_run_in_background(arguments):
            # create a delayed function and execute in background
            function_executor = get_function_executor("composite")
            self.entry.async_create_task(
                self.hass,
                function_executor.execute(
                    self.hass,
                    self.get_delayed_function(function, arguments),
                    arguments,
                    user_input,
                    exposed_entities,
                ),
            )
            result = "Scheduled"
        else:
            result = await function_executor.execute(
                self.hass, function, arguments, user_input, exposed_entities
            )
        return result

    def should_run_in_background(self, arguments) -> bool:
        """Check if function needs delay."""
        return isinstance(arguments, dict) and arguments.get("delay") is not None

    def get_delayed_function(self, function, arguments) -> dict:
        """Execute function with delay."""
        # create a composite function with delay in script function
        return {
            "type": "composite",
            "sequence": [
                {
                    "type": "script",
                    "sequence": [{"delay": arguments["delay"]}],
                },
                function,
            ],
        }


def _last_user_index(messages: list[dict]) -> int:
    """Return the index of the message that started the current turn."""
    return max(i for i, message in enumerate(messages) if message["role"] == "user")


def _has_tool_result(messages: list[dict]) -> bool:
    """Return if a function was already run in the current turn."""
    return any(
        message["role"] in ("tool", "function")
        for message in messages[_last_user_index(messages) :]
    )


def _recovery_attempts(messages: list[dict]) -> list[list[dict]]:
    """Return the whole conversation, its recent part and the current turn only."""
    users = [i for i, message in enumerate(messages) if message["role"] == "user"]
    recent = users[-1 - RECOVERY_EXCHANGES :][0]
    return [
        list(messages),
        [messages[0], *messages[recent:]],
        [messages[0], *messages[users[-1] :]],
    ]


def _unusable_reason(response: ChatCompletion, allow_tools: bool) -> str | None:
    """Return why the response has neither an answer nor a call, or None."""
    if not response.choices or response.choices[0].message is None:
        return f"no choices, error: {getattr(response, 'error', None)}"
    choice = response.choices[0]
    message = choice.message
    # Handled by the caller, less history would not help
    if choice.finish_reason == "length":
        return None
    if choice.finish_reason != "error":
        if message.content and message.content.strip():
            return None
        if allow_tools and (message.tool_calls or message.function_call):
            return None
    native = getattr(choice, "native_finish_reason", None)
    return f"finish_reason: {choice.finish_reason}, {native}"


class OpenAIQueryResponse:
    """OpenAI query response value object."""

    def __init__(
        self, response: ChatCompletion, message: ChatCompletionMessage
    ) -> None:
        """Initialize OpenAI query response value object."""
        self.response = response
        self.message = message

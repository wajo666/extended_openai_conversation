"""Config flow for OpenAI Conversation integration."""

from __future__ import annotations

import logging
import types
from typing import Any

from openai._exceptions import APIConnectionError, AuthenticationError, OpenAIError
import voluptuous as vol
import yaml

from homeassistant.config_entries import (
    ConfigEntry,
    ConfigEntryState,
    ConfigFlow,
    ConfigFlowResult,
    ConfigSubentryFlow,
    SubentryFlowResult,
)
from homeassistant.const import CONF_API_KEY, CONF_NAME
from homeassistant.core import HomeAssistant, callback
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.selector import (
    BooleanSelector,
    SelectOptionDict,
    SelectSelector,
    SelectSelectorConfig,
    SelectSelectorMode,
    TemplateSelector,
    TextSelector,
)

from .const import (
    API_PROVIDERS,
    CONF_API_PROVIDER,
    CONF_API_VERSION,
    CONF_ATTACH_USERNAME,
    CONF_BASE_URL,
    CONF_CHAT_MODEL,
    CONF_CONTEXT_THRESHOLD,
    CONF_CONTEXT_TRUNCATE_STRATEGY,
    CONF_FUNCTIONS,
    CONF_MAX_FUNCTION_CALLS_PER_CONVERSATION,
    CONF_MAX_TOKENS,
    CONF_ORGANIZATION,
    CONF_PROMPT,
    CONF_SKIP_AUTHENTICATION,
    CONF_TEMPERATURE,
    CONF_TOP_P,
    CONF_USE_TOOLS,
    CONTEXT_TRUNCATE_STRATEGIES,
    DEFAULT_API_PROVIDER,
    DEFAULT_ATTACH_USERNAME,
    DEFAULT_CHAT_MODEL,
    DEFAULT_CONF_BASE_URL,
    DEFAULT_CONF_FUNCTIONS,
    DEFAULT_CONTEXT_THRESHOLD,
    DEFAULT_CONTEXT_TRUNCATE_STRATEGY,
    DEFAULT_CONVERSATION_NAME,
    DEFAULT_MAX_FUNCTION_CALLS_PER_CONVERSATION,
    DEFAULT_MAX_TOKENS,
    DEFAULT_NAME,
    DEFAULT_PROMPT,
    DEFAULT_SKIP_AUTHENTICATION,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    DEFAULT_USE_TOOLS,
    DOMAIN,
)
from .helpers import get_authenticated_client, load_functions

_LOGGER = logging.getLogger(__name__)

STEP_USER_DATA_SCHEMA = vol.Schema(
    {
        vol.Optional(CONF_NAME, default="ChatGPT"): str,
        vol.Required(CONF_API_KEY): str,
        vol.Optional(CONF_BASE_URL, default=DEFAULT_CONF_BASE_URL): str,
        vol.Optional(CONF_API_VERSION): str,
        vol.Optional(CONF_ORGANIZATION): str,
        vol.Optional(
            CONF_SKIP_AUTHENTICATION, default=DEFAULT_SKIP_AUTHENTICATION
        ): bool,
        vol.Optional(CONF_API_PROVIDER, default=DEFAULT_API_PROVIDER): SelectSelector(
            SelectSelectorConfig(
                options=[
                    SelectOptionDict(
                        value=api_provider["key"], label=api_provider["label"]
                    )
                    for api_provider in API_PROVIDERS
                ],
                mode=SelectSelectorMode.DROPDOWN,
            )
        ),
    }
)

# The stored key is not sent back to the browser, so it may stay empty here
STEP_RECONFIGURE_DATA_SCHEMA = vol.Schema(
    {
        (vol.Optional(CONF_API_KEY) if key == CONF_API_KEY else key): value
        for key, value in STEP_USER_DATA_SCHEMA.schema.items()
    }
)

# The largest value of the settings with a decimal number, the smallest is 0
DECIMAL_LIMITS = {CONF_TOP_P: 1, CONF_TEMPERATURE: 2}

DEFAULT_CONF_FUNCTIONS_STR = yaml.dump(DEFAULT_CONF_FUNCTIONS, sort_keys=False)

DEFAULT_OPTIONS = types.MappingProxyType(
    {
        CONF_PROMPT: DEFAULT_PROMPT,
        CONF_CHAT_MODEL: DEFAULT_CHAT_MODEL,
        CONF_MAX_TOKENS: DEFAULT_MAX_TOKENS,
        CONF_MAX_FUNCTION_CALLS_PER_CONVERSATION: DEFAULT_MAX_FUNCTION_CALLS_PER_CONVERSATION,
        CONF_TOP_P: DEFAULT_TOP_P,
        CONF_TEMPERATURE: DEFAULT_TEMPERATURE,
        CONF_FUNCTIONS: DEFAULT_CONF_FUNCTIONS_STR,
        CONF_ATTACH_USERNAME: DEFAULT_ATTACH_USERNAME,
        CONF_USE_TOOLS: DEFAULT_USE_TOOLS,
        CONF_CONTEXT_THRESHOLD: DEFAULT_CONTEXT_THRESHOLD,
        CONF_CONTEXT_TRUNCATE_STRATEGY: DEFAULT_CONTEXT_TRUNCATE_STRATEGY,
    }
)


def _parse_decimal(value: str, maximum: float) -> float:
    """Read a number typed with a decimal comma or a decimal point."""
    number = float(value.strip().replace(",", "."))
    if not 0 <= number <= maximum:  # also refuses nan
        raise ValueError(f"{number} is not between 0 and {maximum}")
    return number


async def validate_input(hass: HomeAssistant, data: dict[str, Any]) -> None:
    """Validate the user input allows us to connect.

    Data has the keys from STEP_USER_DATA_SCHEMA with values provided by the user.
    """
    api_key = data[CONF_API_KEY]
    base_url = data.get(CONF_BASE_URL)
    api_version = data.get(CONF_API_VERSION)
    organization = data.get(CONF_ORGANIZATION)
    skip_authentication = data.get(CONF_SKIP_AUTHENTICATION, False)
    api_provider = data.get(CONF_API_PROVIDER)

    if base_url == DEFAULT_CONF_BASE_URL:
        # Do not set base_url if using OpenAI for case of OpenAI's base_url change
        base_url = None
        data.pop(CONF_BASE_URL)

    if api_provider == "azure" and not base_url:
        raise HomeAssistantError("Azure OpenAI requires a custom base URL.")

    await get_authenticated_client(
        hass=hass,
        api_key=api_key,
        base_url=base_url,
        api_version=api_version,
        organization=organization,
        api_provider=api_provider,
        skip_authentication=skip_authentication,
    )


def _stripped(user_input: dict[str, Any]) -> dict[str, Any]:
    """Return the input without the spaces that come along when pasting."""
    return {
        key: value.strip() if isinstance(value, str) else value
        for key, value in user_input.items()
    }


@callback
def _reload_if_not_loaded(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Try the entry again, only a loaded one notices the change by itself."""
    if entry.state is not ConfigEntryState.LOADED and entry.disabled_by is None:
        hass.config_entries.async_schedule_reload(entry.entry_id)


class ExtendedOpenAIConversationConfigFlow(ConfigFlow, domain=DOMAIN):
    """Handle a config flow for OpenAI Conversation."""

    VERSION = 2

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle the initial step."""
        errors: dict[str, str] = {}
        placeholders: dict[str, str] = {}

        if user_input is not None:
            data = _stripped(user_input)
            errors, placeholders = await self._async_check(data)
            if not errors:
                return self.async_create_entry(
                    title=data.get(CONF_NAME, DEFAULT_NAME),
                    data=data,
                    subentries=[
                        {
                            "subentry_type": "conversation",
                            "data": dict(DEFAULT_OPTIONS),
                            "title": DEFAULT_CONVERSATION_NAME,
                            "unique_id": None,
                        }
                    ],
                )

        return self.async_show_form(
            step_id="user",
            data_schema=self.add_suggested_values_to_schema(
                STEP_USER_DATA_SCHEMA, user_input
            ),
            errors=errors,
            description_placeholders=placeholders,
        )

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Change the connection of an existing entry, its agents stay."""
        entry = self._get_reconfigure_entry()
        errors: dict[str, str] = {}
        placeholders: dict[str, str] = {}

        if user_input is not None:
            data = _stripped(user_input)
            if not data.get(CONF_API_KEY):
                if data.get(CONF_BASE_URL) == entry.data.get(
                    CONF_BASE_URL, DEFAULT_CONF_BASE_URL
                ):
                    data[CONF_API_KEY] = entry.data[CONF_API_KEY]
                else:
                    # Never hand the key of one provider to another one
                    errors[CONF_API_KEY] = "api_key_required"
            if not errors:
                errors, placeholders = await self._async_check(data)
            if not errors:
                result = self.async_update_and_abort(
                    entry, title=data.get(CONF_NAME, entry.title), data=data
                )
                _reload_if_not_loaded(self.hass, entry)
                return result

        suggested = user_input or {
            **entry.data,
            CONF_NAME: entry.title,
            CONF_API_KEY: None,
        }
        return self.async_show_form(
            step_id="reconfigure",
            data_schema=self.add_suggested_values_to_schema(
                STEP_RECONFIGURE_DATA_SCHEMA, suggested
            ),
            errors=errors,
            description_placeholders=placeholders,
        )

    async def _async_check(
        self, data: dict[str, Any]
    ) -> tuple[dict[str, str], dict[str, str]]:
        """Connect to the provider, return errors and their placeholders."""
        try:
            await validate_input(self.hass, data)
        except APIConnectionError:
            return {"base": "cannot_connect"}, {}
        except AuthenticationError:
            return {"base": "invalid_auth"}, {}
        except (OpenAIError, HomeAssistantError) as err:
            return {"base": "provider_error"}, {"error": str(err)[:300]}
        except Exception:  # pylint: disable=broad-except
            _LOGGER.exception("Unexpected exception")
            return {"base": "unknown"}, {}
        return {}, {}

    @classmethod
    @callback
    def async_get_supported_subentry_types(
        cls, config_entry: ConfigEntry
    ) -> dict[str, type[ConfigSubentryFlow]]:
        """Return subentries supported by this integration."""
        return {"conversation": ExtendedOpenAISubentryFlowHandler}


class ExtendedOpenAISubentryFlowHandler(ConfigSubentryFlow):
    """Flow for managing OpenAI subentries."""

    options: dict[str, Any]

    @property
    def _is_new(self) -> bool:
        """Return if this is a new subentry."""
        return self.source == "user"

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Add a subentry."""
        self.options = dict(DEFAULT_OPTIONS)
        return await self.async_step_init()

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Handle reconfiguration of a subentry."""
        self.options = dict(self._get_reconfigure_subentry().data)
        return await self.async_step_init()

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Manage the options."""
        entry = self._get_entry()
        # An existing agent can be changed even when the provider does not respond
        if self._is_new and entry.state is not ConfigEntryState.LOADED:
            return self.async_abort(reason="entry_not_loaded")

        errors: dict[str, str] = {}
        placeholders: dict[str, str] = {}

        if user_input is not None:
            data = dict(user_input)
            for key, maximum in DECIMAL_LIMITS.items():
                try:
                    data[key] = _parse_decimal(user_input[key], maximum)
                except ValueError:
                    errors[key] = f"invalid_{key}"
            try:
                load_functions(user_input.get(CONF_FUNCTIONS))
            except HomeAssistantError as err:
                errors[CONF_FUNCTIONS] = "invalid_functions"
                placeholders["error"] = str(err)

            if errors:
                errors["base"] = "check_fields"
                self.options = user_input
            elif self._is_new:
                title = data.pop(CONF_NAME, DEFAULT_NAME)
                return self.async_create_entry(title=title, data=data)
            else:
                result = self.async_update_and_abort(
                    entry, self._get_reconfigure_subentry(), data=data
                )
                _reload_if_not_loaded(self.hass, entry)
                return result

        schema = self.openai_config_option_schema(self.options)

        if self._is_new:
            schema = {
                vol.Optional(
                    CONF_NAME, default=self.options.get(CONF_NAME, DEFAULT_NAME)
                ): str,
                **schema,
            }

        return self.async_show_form(
            step_id="init",
            data_schema=vol.Schema(schema),
            errors=errors,
            description_placeholders=placeholders,
        )

    def openai_config_option_schema(self, options: dict[str, Any]) -> dict:
        """Return a schema for OpenAI completion options."""

        # Text fields, because a number field of the browser accepts only the
        # separator of its own language: "0,4" typed elsewhere arrived as 4.
        def decimal(key: str, default: float) -> vol.Optional:
            return vol.Optional(
                key,
                description={"suggested_value": str(options.get(key, default))},
                default=str(default),
            )

        return {
            vol.Optional(
                CONF_CHAT_MODEL,
                description={"suggested_value": options.get(CONF_CHAT_MODEL)},
                default=DEFAULT_CHAT_MODEL,
            ): str,
            vol.Optional(
                CONF_MAX_TOKENS,
                description={"suggested_value": options.get(CONF_MAX_TOKENS)},
                default=DEFAULT_MAX_TOKENS,
            ): vol.All(int, vol.Range(min=1)),
            decimal(CONF_TOP_P, DEFAULT_TOP_P): TextSelector(),
            decimal(CONF_TEMPERATURE, DEFAULT_TEMPERATURE): TextSelector(),
            vol.Optional(
                CONF_MAX_FUNCTION_CALLS_PER_CONVERSATION,
                description={
                    "suggested_value": options.get(
                        CONF_MAX_FUNCTION_CALLS_PER_CONVERSATION,
                    )
                },
                default=DEFAULT_MAX_FUNCTION_CALLS_PER_CONVERSATION,
            ): vol.All(int, vol.Range(min=0)),
            # Below the short fields: the dialog jumps to its first field, a long
            # prompt there hides the messages of a refused form.
            vol.Optional(
                CONF_PROMPT,
                description={"suggested_value": options.get(CONF_PROMPT)},
                default=DEFAULT_PROMPT,
            ): TemplateSelector(),
            vol.Optional(
                CONF_FUNCTIONS,
                description={"suggested_value": options.get(CONF_FUNCTIONS)},
                default=DEFAULT_CONF_FUNCTIONS_STR,
            ): TemplateSelector(),
            vol.Optional(
                CONF_ATTACH_USERNAME,
                description={"suggested_value": options.get(CONF_ATTACH_USERNAME)},
                default=DEFAULT_ATTACH_USERNAME,
            ): BooleanSelector(),
            vol.Optional(
                CONF_USE_TOOLS,
                description={"suggested_value": options.get(CONF_USE_TOOLS)},
                default=DEFAULT_USE_TOOLS,
            ): BooleanSelector(),
            vol.Optional(
                CONF_CONTEXT_THRESHOLD,
                description={"suggested_value": options.get(CONF_CONTEXT_THRESHOLD)},
                default=DEFAULT_CONTEXT_THRESHOLD,
            ): vol.All(int, vol.Range(min=1)),
            vol.Optional(
                CONF_CONTEXT_TRUNCATE_STRATEGY,
                description={
                    "suggested_value": options.get(
                        CONF_CONTEXT_TRUNCATE_STRATEGY,
                    )
                },
                default=DEFAULT_CONTEXT_TRUNCATE_STRATEGY,
            ): SelectSelector(
                SelectSelectorConfig(
                    options=[
                        SelectOptionDict(value=strategy["key"], label=strategy["label"])
                        for strategy in CONTEXT_TRUNCATE_STRATEGIES
                    ],
                    mode=SelectSelectorMode.DROPDOWN,
                )
            ),
        }

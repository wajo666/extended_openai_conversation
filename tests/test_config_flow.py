"""Tests for the settings dialogs, run against a real Home Assistant core."""

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from openai import APIConnectionError, AuthenticationError, BadRequestError
import pytest
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.extended_openai_conversation.config_flow import DEFAULT_OPTIONS
from custom_components.extended_openai_conversation.const import DOMAIN
from homeassistant.config_entries import ConfigEntryState, ConfigSubentryData
from homeassistant.setup import async_setup_component

FUNCTIONS = """
- spec: {name: execute_services, description: d, parameters: {type: object}}
  function: {type: native, name: execute_service}
"""
CONNECTION = {
    "name": "Provider",
    "api_key": "key-1",
    "base_url": "https://one.example/v1",
    "skip_authentication": False,
    "api_provider": "openai",
}


def _status_error(cls, status, message):
    request = httpx.Request("GET", "https://one.example/v1/models")
    return cls(message, response=httpx.Response(status, request=request), body=None)


CANNOT_CONNECT = APIConnectionError(request=MagicMock())
INVALID_AUTH = _status_error(AuthenticationError, 401, "bad key")
REFUSED = _status_error(BadRequestError, 400, "API key not valid")


@pytest.fixture(autouse=True)
async def client(recorder_mock, hass, enable_custom_integrations):
    """Replace the connection to the provider in every place that opens one."""
    assert await async_setup_component(hass, "homeassistant", {})
    base = "custom_components.extended_openai_conversation"
    mock = AsyncMock(return_value=MagicMock())
    with (
        patch(f"{base}.get_authenticated_client", mock),
        patch(f"{base}.config_flow.get_authenticated_client", mock),
    ):
        yield mock


@pytest.fixture
async def entry(hass, client):
    """Return a loaded entry with one conversation agent."""
    config_entry = MockConfigEntry(
        domain=DOMAIN,
        title="Provider",
        version=2,
        data=dict(CONNECTION),
        subentries_data=[
            ConfigSubentryData(
                subentry_type="conversation",
                title="Agent",
                unique_id=None,
                data={**DEFAULT_OPTIONS, "functions": FUNCTIONS, "chat_model": "old"},
            )
        ],
    )
    config_entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(config_entry.entry_id)
    await hass.async_block_till_done()
    assert config_entry.state is ConfigEntryState.LOADED
    return config_entry


def agent(entry):
    """Return the only agent of the entry."""
    return next(iter(entry.subentries.values()))


async def open_agent(hass, entry):
    """Open the settings of the agent."""
    return await entry.start_subentry_reconfigure_flow(hass, agent(entry).subentry_id)


async def submit_agent(hass, flow, **changes):
    """Send the form the way the frontend does, with some fields changed."""
    values = {}
    for key in flow["data_schema"].schema:
        if key.description and key.description.get("suggested_value") is not None:
            values[key.schema] = key.description["suggested_value"]
    return await hass.config_entries.subentries.async_configure(
        flow["flow_id"], {**values, **changes}
    )


def suggested(result, field):
    """Return the value the form shows in a field."""
    key = next(k for k in result["data_schema"].schema if k == field)
    return (key.description or {}).get("suggested_value")


async def test_change_model(hass, entry):
    """A changed model is saved, everything else stays."""
    before = dict(agent(entry).data)
    result = await submit_agent(hass, await open_agent(hass, entry), chat_model="new")
    await hass.async_block_till_done()
    assert result["reason"] == "reconfigure_successful"
    # the template fields drop a trailing newline
    before["prompt"] = before["prompt"].strip()
    before["functions"] = before["functions"].strip()
    assert dict(agent(entry).data) == {**before, "chat_model": "new"}
    assert entry.state is ConfigEntryState.LOADED


@pytest.mark.parametrize(
    ("functions", "detail"),
    [
        ("- spec: {name: x\n  bad", "line"),
        ("just text", "list"),
        ("- spec: {name: x}", "function"),
        ("- function: {type: native, name: execute_service}", "spec"),
        ("- spec: {name: x}\n  function: {type: nonsense}", "nonsense"),
        ("- spec: {name: x}\n  function: {type: native}", "name"),
    ],
)
async def test_broken_functions_are_refused(hass, entry, functions, detail):
    """Broken functions stop every answer, so they must not be saved."""
    before = dict(agent(entry).data)
    result = await submit_agent(
        hass, await open_agent(hass, entry), functions=functions, chat_model="new"
    )
    assert result["type"] == "form"
    assert result["errors"]["functions"] == "invalid_functions"
    assert detail in result["description_placeholders"]["error"]
    assert dict(agent(entry).data) == before
    # what was typed is still there and can be corrected
    assert suggested(result, "functions") == functions
    assert suggested(result, "chat_model") == "new"
    result = await submit_agent(hass, result, functions=FUNCTIONS)
    assert result["reason"] == "reconfigure_successful"
    assert agent(entry).data["chat_model"] == "new"


@pytest.mark.parametrize(
    ("typed", "stored"),
    [("0,4", 0.4), ("0.4", 0.4), (" 0,25 ", 0.25), ("1", 1.0), ("0", 0.0), (",5", 0.5)],
)
async def test_decimal_comma_and_point(hass, entry, typed, stored):
    """Both separators work, a browser number field drops the foreign one."""
    flow = await open_agent(hass, entry)
    result = await submit_agent(hass, flow, temperature=typed, top_p=typed)
    assert result["reason"] == "reconfigure_successful"
    for field in ("temperature", "top_p"):
        assert agent(entry).data[field] == stored
        assert isinstance(agent(entry).data[field], float)


async def test_temperature_above_one(hass, entry):
    """Providers accept a temperature up to 2."""
    flow = await open_agent(hass, entry)
    result = await submit_agent(hass, flow, temperature="1,2")
    assert result["reason"] == "reconfigure_successful"
    assert agent(entry).data["temperature"] == 1.2


@pytest.mark.parametrize(
    ("field", "typed"),
    [
        ("temperature", "2,1"),
        ("temperature", "04"),
        ("temperature", "-0,1"),
        ("temperature", "warm"),
        ("temperature", "nan"),
        ("temperature", "0,1,2"),
        ("top_p", "1,1"),
        ("top_p", "x"),
    ],
)
async def test_wrong_decimal_number_can_be_corrected(hass, entry, field, typed):
    """A wrong number is refused with a reason, what was typed stays."""
    before = dict(agent(entry).data)
    flow = await open_agent(hass, entry)
    result = await submit_agent(hass, flow, **{field: typed, "chat_model": "new"})
    assert result["type"] == "form"
    # the prompt can be long, so the top of the form points to the marked field
    assert result["errors"] == {field: f"invalid_{field}", "base": "check_fields"}
    assert dict(agent(entry).data) == before
    assert suggested(result, field) == typed
    assert suggested(result, "chat_model") == "new"
    result = await submit_agent(hass, result, **{field: "0,7"})
    assert result["reason"] == "reconfigure_successful"
    assert agent(entry).data[field] == 0.7


async def test_long_fields_are_below_the_short_ones(hass, entry):
    """The dialog jumps to its first field, a long one hides the messages."""
    fields = [str(key) for key in (await open_agent(hass, entry))["data_schema"].schema]
    assert fields[0] == "chat_model"
    assert fields.index("prompt") > fields.index("temperature")


async def test_all_mistakes_are_shown_at_once(hass, entry):
    """Nobody has to correct the form one field at a time."""
    flow = await open_agent(hass, entry)
    result = await submit_agent(
        hass, flow, temperature="x", top_p="x", functions="just text"
    )
    assert set(result["errors"]) == {"base", "temperature", "top_p", "functions"}


async def test_emptied_number_means_the_default(hass, entry):
    """The frontend leaves out an emptied field."""
    flow = await open_agent(hass, entry)
    result = await hass.config_entries.subentries.async_configure(
        flow["flow_id"], {"functions": FUNCTIONS}
    )
    assert result["reason"] == "reconfigure_successful"
    for field in ("temperature", "top_p"):
        assert agent(entry).data[field] == DEFAULT_OPTIONS[field]


@pytest.mark.parametrize(
    "change",
    [
        {"max_tokens": 0},
        {"context_threshold": 0},
        {"max_function_calls_per_conversation": -1},
    ],
)
async def test_senseless_numbers_are_refused(hass, entry, change):
    """Numbers the agent cannot work with are not saved."""
    flow = await open_agent(hass, entry)
    with pytest.raises(Exception, match="value|small|Schema"):
        await submit_agent(hass, flow, **change)


@pytest.mark.parametrize("error", [CANNOT_CONNECT, INVALID_AUTH])
async def test_agent_can_be_edited_while_provider_fails(hass, entry, client, error):
    """The settings open and save while the entry is not loaded."""
    client.side_effect = error
    await hass.config_entries.async_reload(entry.entry_id)
    assert entry.state is not ConfigEntryState.LOADED
    flow = await open_agent(hass, entry)
    assert flow["type"] == "form"
    client.side_effect = None
    result = await submit_agent(hass, flow, chat_model="new")
    await hass.async_block_till_done()
    assert result["reason"] == "reconfigure_successful"
    assert agent(entry).data["chat_model"] == "new"
    assert entry.state is ConfigEntryState.LOADED


async def open_connection(hass, entry):
    """Open the connection settings of the entry."""
    return await entry.start_reconfigure_flow(hass)


async def test_change_provider(hass, entry, client):
    """Key and address can be changed without losing the agent."""
    before = dict(agent(entry).data)
    flow = await open_connection(hass, entry)
    assert flow["type"] == "form"
    assert suggested(flow, "base_url") == "https://one.example/v1"
    assert suggested(flow, "api_key") is None
    result = await hass.config_entries.flow.async_configure(
        flow["flow_id"],
        {
            "name": "Other",
            "api_key": " key-2\n",
            "base_url": "https://two.example/v1",
        },
    )
    await hass.async_block_till_done()
    assert result["reason"] == "reconfigure_successful"
    assert entry.title == "Other"
    assert entry.data["api_key"] == "key-2"
    assert entry.data["base_url"] == "https://two.example/v1"
    assert dict(agent(entry).data) == before
    assert entry.state is ConfigEntryState.LOADED
    assert client.await_args.kwargs["api_key"] == "key-2"


async def test_empty_key_keeps_the_stored_one(hass, entry):
    """The key does not have to be typed again to change something else."""
    flow = await open_connection(hass, entry)
    result = await hass.config_entries.flow.async_configure(
        flow["flow_id"],
        {"name": "Renamed", "base_url": "https://one.example/v1"},
    )
    await hass.async_block_till_done()
    assert result["reason"] == "reconfigure_successful"
    assert entry.title == "Renamed"
    assert entry.data["api_key"] == "key-1"


async def test_stored_key_is_not_sent_to_another_address(hass, entry, client):
    """A new address needs its own key."""
    client.reset_mock()
    flow = await open_connection(hass, entry)
    result = await hass.config_entries.flow.async_configure(
        flow["flow_id"], {"name": "x", "base_url": "https://two.example/v1"}
    )
    assert result["errors"] == {"api_key": "api_key_required"}
    assert suggested(result, "base_url") == "https://two.example/v1"
    client.assert_not_awaited()


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (CANNOT_CONNECT, "cannot_connect"),
        (INVALID_AUTH, "invalid_auth"),
        (REFUSED, "provider_error"),
    ],
)
async def test_failed_check_changes_nothing(hass, entry, client, error, expected):
    """A connection that does not work is not saved."""
    flow = await open_connection(hass, entry)
    client.side_effect = error
    result = await hass.config_entries.flow.async_configure(
        flow["flow_id"],
        {"name": "x", "api_key": "key-2", "base_url": "https://two.example/v1"},
    )
    assert result["errors"] == {"base": expected}
    assert entry.data["api_key"] == "key-1"
    assert entry.state is ConfigEntryState.LOADED


async def test_connection_can_be_repaired(hass, entry, client):
    """A refused key can be replaced and the entry starts again."""
    client.side_effect = INVALID_AUTH
    await hass.config_entries.async_reload(entry.entry_id)
    assert entry.state is ConfigEntryState.SETUP_ERROR
    flow = await open_connection(hass, entry)
    client.side_effect = None
    result = await hass.config_entries.flow.async_configure(
        flow["flow_id"],
        {"name": "x", "api_key": "key-2", "base_url": "https://one.example/v1"},
    )
    await hass.async_block_till_done()
    assert result["reason"] == "reconfigure_successful"
    assert entry.state is ConfigEntryState.LOADED


async def test_new_entry_keeps_typed_values_after_an_error(hass, client):
    """A failed check does not empty the form."""
    flow = await hass.config_entries.flow.async_init(DOMAIN, context={"source": "user"})
    client.side_effect = CANNOT_CONNECT
    result = await hass.config_entries.flow.async_configure(
        flow["flow_id"], dict(CONNECTION)
    )
    assert result["errors"] == {"base": "cannot_connect"}
    assert suggested(result, "api_key") == "key-1"
    assert suggested(result, "base_url") == "https://one.example/v1"
    client.side_effect = None
    result = await hass.config_entries.flow.async_configure(
        flow["flow_id"], dict(CONNECTION)
    )
    await hass.async_block_till_done()
    assert result["type"] == "create_entry"
    assert result["result"].state is ConfigEntryState.LOADED


async def test_new_agent_with_broken_functions(hass, entry):
    """The name typed for a new agent survives a refused form."""
    manager = hass.config_entries.subentries
    flow = await manager.async_init(
        (entry.entry_id, "conversation"), context={"source": "user"}
    )
    result = await manager.async_configure(
        flow["flow_id"], {"name": "Second", "functions": "text"}
    )
    assert result["errors"]["functions"] == "invalid_functions"
    result = await manager.async_configure(flow["flow_id"], {"functions": FUNCTIONS})
    await hass.async_block_till_done()
    assert result["type"] == "create_entry"
    assert result["data"]["temperature"] == DEFAULT_OPTIONS["temperature"]
    assert result["title"] == "Second"
    assert "name" not in result["data"]


async def test_new_agent_needs_a_running_service(hass, entry, client):
    """There is a text for the reason a new agent cannot be added."""
    client.side_effect = CANNOT_CONNECT
    await hass.config_entries.async_reload(entry.entry_id)
    result = await hass.config_entries.subentries.async_init(
        (entry.entry_id, "conversation"), context={"source": "user"}
    )
    assert result["reason"] == "entry_not_loaded"

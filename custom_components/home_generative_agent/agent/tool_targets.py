"""Which service calls a tool of the language model will make, for the gateway."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .helpers import (
    READ_ONLY_INTENTS,
    IntentServiceCall,
    base_tool_name,
    intent_service_calls,
    intent_target_states,
    is_actuating_intent,
)
from .indirect_pin import script_tool_entity_id

if TYPE_CHECKING:
    from collections.abc import Mapping

    from homeassistant.core import HomeAssistant

# The service each of Home Assistant's device intents calls.
_DEVICE_INTENT_SERVICES: dict[str, tuple[str, str]] = {
    "HassLightSet": ("light", "turn_on"),
    "HassFanSetSpeed": ("fan", "set_percentage"),
    "HassClimateSetTemperature": ("climate", "set_temperature"),
    "HassVacuumStart": ("vacuum", "start"),
    "HassVacuumReturnToBase": ("vacuum", "return_to_base"),
    "HassVacuumCleanArea": ("vacuum", "clean_area"),
    "HassSetVolume": ("media_player", "volume_set"),
    "HassSetVolumeRelative": ("media_player", "volume_set"),
    "HassMediaPause": ("media_player", "media_pause"),
    "HassMediaUnpause": ("media_player", "media_play"),
    "HassMediaNext": ("media_player", "media_next_track"),
    "HassMediaPrevious": ("media_player", "media_previous_track"),
    "HassMediaPlayerMute": ("media_player", "volume_mute"),
    "HassMediaPlayerUnmute": ("media_player", "volume_mute"),
    "HassMediaSearchAndPlay": ("media_player", "play_media"),
    "HassLawnMowerStartMowing": ("lawn_mower", "start_mowing"),
    "HassLawnMowerDock": ("lawn_mower", "dock"),
    "HassHumidifierSetpoint": ("humidifier", "set_humidity"),
    "HassHumidifierMode": ("humidifier", "set_mode"),
}
_READ_TOOLS = frozenset({"GetLiveContext", "GetDateTime"})


def tool_calls(  # noqa: PLR0911
    hass: HomeAssistant, tool_name: str, tool_args: Mapping[str, Any]
) -> tuple[str, list[IntentServiceCall]]:
    """
    Return what the tool is and the service calls it makes, one per entity.

    ``acts`` with its calls; or no calls and why: ``read`` (it only asks),
    ``no_target`` (nothing in the house matches), ``unresolved`` (it acts, but
    its targets cannot be read) or ``other`` (a tool this list does not know).
    """
    base = base_tool_name(tool_name)
    if base in READ_ONLY_INTENTS or base in _READ_TOOLS:
        return "read", []
    if is_actuating_intent(tool_name):
        calls = intent_service_calls(hass, tool_name, tool_args)
        if calls is None:
            return "unresolved", []
        calls = [c for c in calls if c.entity_id]
        return ("acts" if calls else "no_target"), calls
    if (known := _DEVICE_INTENT_SERVICES.get(base)) is not None:
        states = intent_target_states(hass, tool_name, tool_args)
        if states is None:
            return "unresolved", []
        domain, service = known
        calls = [
            IntentServiceCall(domain, service, s.entity_id)
            for s in states
            if s.domain == domain
        ]
        return ("acts" if calls else "no_target"), calls
    if (script := script_tool_entity_id(tool_name)) is not None:
        return "acts", [IntentServiceCall("script", "turn_on", script)]
    return "other", []


__all__ = ["tool_calls"]

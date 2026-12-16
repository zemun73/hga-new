"""ICEMAN music: installs its scripts and automations and exposes ma_api.

Everything ships inside the integration. At startup the scripts and
automations in ``iceman/music.yaml`` are written to scripts.yaml and
automations.yaml (by id, the way the HA editor stores them) and reloaded, so a
HACS update refreshes them. Music Assistant is reached through the already
connected client of the Music Assistant integration: no token is needed.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import voluptuous as vol
from homeassistant.core import HomeAssistant, ServiceCall, SupportsResponse
from homeassistant.exceptions import HomeAssistantError
from homeassistant.util import yaml as yaml_util

from .const import DOMAIN

SERVICE_MA_API = "ma_api"
LOGGER = logging.getLogger(__name__)
_DATA = Path(__file__).parent / "iceman" / "music.yaml"
_MA_DOMAIN = "music_assistant"


def _ma_entry(hass: HomeAssistant) -> Any:
    for entry in hass.config_entries.async_entries(_MA_DOMAIN):
        if getattr(entry, "runtime_data", None) is not None:
            return entry
    return None


async def _handle_ma_api(hass: HomeAssistant, call: ServiceCall) -> dict[str, Any]:
    entry = _ma_entry(hass)
    if entry is None:
        msg = "Music Assistant integration is not loaded"
        raise HomeAssistantError(msg)
    args = call.data.get("args") or {}
    result = await entry.runtime_data.mass.send_command(call.data["command"], **args)
    return {"content": result}


def async_register_ma_api(hass: HomeAssistant) -> None:
    """Register home_generative_agent.ma_api (once per run)."""
    if hass.services.has_service(DOMAIN, SERVICE_MA_API):
        return

    async def _svc(call: ServiceCall) -> dict[str, Any]:
        return await _handle_ma_api(hass, call)

    hass.services.async_register(
        DOMAIN,
        SERVICE_MA_API,
        _svc,
        schema=vol.Schema({vol.Required("command"): str, vol.Optional("args"): dict}),
        supports_response=SupportsResponse.OPTIONAL,
    )


def _merge(hass: HomeAssistant, ma_id: str, source: Path = _DATA) -> tuple[bool, bool]:
    """Blocking: write changed scripts/automations. Returns (scripts, autos)."""
    text = source.read_text(encoding="utf-8").replace("__MA_ENTRY__", ma_id)
    data = yaml_util.parse_yaml(text)

    spath = Path(hass.config.path("scripts.yaml"))
    scripts = yaml_util.load_yaml(str(spath)) if spath.exists() else {}
    scripts = scripts if isinstance(scripts, dict) else {}
    s_changed = False
    for sid, cfg in data["script"].items():
        if scripts.get(sid) != cfg:
            scripts[sid] = cfg
            s_changed = True
    if s_changed:
        yaml_util.save_yaml(str(spath), scripts)

    apath = Path(hass.config.path("automations.yaml"))
    autos = yaml_util.load_yaml(str(apath)) if apath.exists() else []
    autos = autos if isinstance(autos, list) else []
    index = {a.get("id"): i for i, a in enumerate(autos) if isinstance(a, dict)}
    a_changed = False
    for cfg in data["automation"]:
        i = index.get(cfg["id"])
        if i is None:
            autos.append(cfg)
            a_changed = True
        elif autos[i] != cfg:
            autos[i] = cfg
            a_changed = True
    if a_changed:
        yaml_util.save_yaml(str(apath), autos)
    return s_changed, a_changed


async def async_install(hass: HomeAssistant) -> None:
    """Install or refresh the ICEMAN music scripts and automations."""
    entry = _ma_entry(hass)
    if entry is None:
        LOGGER.info("ICEMAN music: Music Assistant not loaded, install skipped")
        return
    try:
        s_changed, a_changed = await hass.async_add_executor_job(
            _merge, hass, entry.entry_id
        )
        if s_changed:
            await hass.services.async_call("script", "reload", blocking=True)
        if a_changed:
            await hass.services.async_call("automation", "reload", blocking=True)
        LOGGER.info(
            "ICEMAN music installed (scripts changed=%s, automations changed=%s)",
            s_changed,
            a_changed,
        )
    except Exception:
        LOGGER.exception("ICEMAN music install failed")

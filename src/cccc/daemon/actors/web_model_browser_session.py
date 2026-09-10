"""Shared projected ChatGPT browser session for ChatGPT Web Model actors.

The Web settings/runtime panels and default browser delivery use the same
daemon-owned browser session.
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import Any

from ..browser.projected_browser_runtime import ProjectedBrowserSessionManager, _wait_cdp_endpoint
from ...util.time import parse_utc_iso, utc_now_iso
from ...ports.web_model_browser_sidecar import (
    CHATGPT_URL,
    _conversation_belongs_to_project,
    _conversation_url_from_tab,
    _normalize_chatgpt_url,
    _project_url_from_tab,
    chatgpt_browser_session_status,
    chatgpt_browser_profile_dir,
    close_chatgpt_browser_session,
    read_chatgpt_browser_process_state,
    read_chatgpt_browser_state,
    record_chatgpt_browser_process_state,
    record_chatgpt_browser_state,
    reset_chatgpt_browser_actor_runtime_state,
)
from .web_model_browser_recovery_watcher import (
    ensure_web_model_browser_recovery_watcher,
    stop_all_web_model_browser_recovery_watchers,
    stop_web_model_browser_recovery_watcher,
)

_MANAGER = ProjectedBrowserSessionManager(
    idle_message="No projected ChatGPT browser session is active.",
)
_CHANNEL_CANDIDATES = ("chrome", "msedge")
_HOST_SESSION_KEY = "chatgpt_web_host"
_SESSION_WRITE_LOCKS_GUARD = threading.RLock()
_SESSION_WRITE_LOCKS: dict[str, threading.RLock] = {}
_HOST_WRITE_LOCK = threading.RLock()
_STARTING_STALE_SECONDS = 30.0
_WARMUP_RETRY_SECONDS = 30.0
_WARMUP_LOCK = threading.RLock()
_WARMUP_IN_FLIGHT: set[str] = set()
_WARMUP_LAST_ATTEMPT: dict[str, float] = {}


def _session_key(group_id: str, actor_id: str) -> str:
    gid = str(group_id or "").strip()
    aid = str(actor_id or "").strip()
    return f"chatgpt_web:{gid}:{aid}"


def _page_tag(group_id: str, actor_id: str) -> str:
    return f"web_model:{str(group_id or '').strip()}:{str(actor_id or '').strip()}"


def _session_write_lock(group_id: str, actor_id: str) -> threading.RLock:
    key = _session_key(group_id, actor_id)
    with _SESSION_WRITE_LOCKS_GUARD:
        lock = _SESSION_WRITE_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _SESSION_WRITE_LOCKS[key] = lock
        return lock


def _metadata(snapshot: dict[str, Any] | None) -> dict[str, Any]:
    raw = (snapshot or {}).get("metadata")
    return dict(raw) if isinstance(raw, dict) else {}


def _record_shared_browser_process(group_id: str, actor_id: str, snapshot: dict[str, Any]) -> None:
    meta = _metadata(snapshot)
    if str((snapshot or {}).get("state") or "").strip().lower() != "ready":
        return
    # Actor lanes connected with connect_over_cdp merely adopt the shared Chrome
    # host. Their metadata is a point-in-time copy from when that lane was opened
    # and can outlive a host restart. Letting an adopted lane rewrite the global
    # browser-process record can resurrect a dead PID/CDP port and make readiness
    # fail even while the replacement host and composer are healthy. Only the
    # host session itself is authoritative for the shared process identity.
    if bool(meta.get("adopted")):
        return
    cdp_port = int(meta.get("cdp_port") or 0)
    if cdp_port <= 0:
        return
    profile_dir = chatgpt_browser_profile_dir(group_id, actor_id)
    record_chatgpt_browser_process_state(
        {
            "pid": int(meta.get("pid") or 0),
            "cdp_port": cdp_port,
            "browser_binary": str(meta.get("browser_binary") or ""),
            "profile_dir": str(profile_dir),
            "visibility": "projected",
            "display": str(meta.get("display") or ""),
            "display_owned": bool(meta.get("display_owned")),
            "display_owner": str(meta.get("display_owner") or ""),
            "started_at": str(meta.get("started_at") or snapshot.get("started_at") or ""),
            "last_tab_url": str(snapshot.get("url") or CHATGPT_URL),
        }
    )


def _record_projected_browser_state(group_id: str, actor_id: str, snapshot: dict[str, Any]) -> None:
    snapshot_state = str((snapshot or {}).get("state") or "").strip().lower()
    if snapshot_state == "failed":
        error = (snapshot or {}).get("error")
        message = ""
        if isinstance(error, dict):
            message = str(error.get("message") or "").strip()
        record_chatgpt_browser_state(
            group_id,
            actor_id,
            {"last_error": message or str((snapshot or {}).get("message") or "").strip()},
        )
        return
    if snapshot_state != "ready":
        return
    _record_shared_browser_process(group_id, actor_id, snapshot)
    record_chatgpt_browser_state(
        group_id,
        actor_id,
        {
            "last_tab_url": str(snapshot.get("url") or CHATGPT_URL),
            "last_error": "",
        },
    )


def _close_prior_browser_state(group_id: str, actor_id: str) -> None:
    try:
        close_chatgpt_browser_session(group_id, actor_id)
    except Exception:
        pass


def _open_url_for_actor(group_id: str, actor_id: str) -> str:
    state = read_chatgpt_browser_state(group_id, actor_id)
    if bool(state.get("pending_new_chat_bind")):
        return _normalize_chatgpt_url(state.get("pending_new_chat_url")) or CHATGPT_URL
    conversation_url = _conversation_url_from_tab(state.get("conversation_url"))
    if conversation_url:
        return conversation_url
    project_url = _project_url_from_tab(state.get("project_url"))
    if project_url:
        return project_url
    return CHATGPT_URL


def get_web_model_chatgpt_conversation_state(
    *, group_id: str, actor_id: str, inspect_page: bool = False
) -> dict[str, Any]:
    """Return durable binding state and optionally inspect live browser readiness."""
    state = read_chatgpt_browser_state(group_id, actor_id)
    conversation_url = _conversation_url_from_tab(state.get("conversation_url"))
    project_url = (
        _project_url_from_tab(state.get("project_url"))
        or _project_url_from_tab(conversation_url)
        or _project_url_from_tab(state.get("pending_new_chat_url"))
        or _project_url_from_tab(state.get("last_tab_url"))
    )
    binding_error = str(state.get("last_error") or "")
    if conversation_url and not project_url:
        binding_error = "chatgpt_conversation_outside_required_project"
    result = {
        "has_bound_conversation": bool(conversation_url and project_url),
        "has_project": bool(project_url),
        "project_url": project_url,
        "pending_new_chat_bind": bool(state.get("pending_new_chat_bind")),
        "pending_new_chat_bind_started_at": str(state.get("pending_new_chat_bind_started_at") or ""),
        "rotation_pending": bool(state.get("rotation_pending")),
        "rotation_started_at": str(state.get("rotation_started_at") or ""),
        "new_chat_bound_at": str(state.get("new_chat_bound_at") or ""),
        "target_saved_at": str(state.get("target_saved_at") or ""),
        "last_error": binding_error,
    }
    if inspect_page:
        live = chatgpt_browser_session_status(group_id, actor_id)
        rate_limited = bool(live.get("rate_limited"))
        result.update(
            {
                "browser_ready": bool(live.get("ready")) and not rate_limited,
                "rate_limited": rate_limited,
                "rate_limit_reason": str(live.get("rate_limit_reason") or ""),
                "generating": bool(live.get("generating")),
            }
        )
    return result


def prepare_web_model_chatgpt_new_conversation(
    *, group_id: str, actor_id: str, project_url: str = ""
) -> dict[str, Any]:
    """Arm the next browser delivery to create and bind a fresh ChatGPT conversation."""
    state = read_chatgpt_browser_state(group_id, actor_id)
    requested_project = _project_url_from_tab(project_url)
    if str(project_url or "").strip() and not requested_project:
        raise RuntimeError("chatgpt_project_url_invalid")
    existing_project = (
        _project_url_from_tab(state.get("project_url"))
        or _project_url_from_tab(state.get("conversation_url"))
        or _project_url_from_tab(state.get("pending_new_chat_url"))
        or _project_url_from_tab(state.get("last_tab_url"))
    )
    if (
        requested_project
        and existing_project
        and not _conversation_belongs_to_project(requested_project, existing_project)
    ):
        raise RuntimeError("chatgpt_project_mismatch")
    target_project = requested_project or existing_project
    if not target_project:
        raise RuntimeError("chatgpt_project_required; root ChatGPT fallback is disabled")
    saved_at = utc_now_iso()
    record_chatgpt_browser_state(
        group_id,
        actor_id,
        {
            "conversation_url": "",
            "project_url": target_project,
            "pending_new_chat_bind": True,
            "pending_new_chat_url": target_project,
            "pending_new_chat_bind_started_at": saved_at,
            "pending_new_chat_submitted": False,
            "pending_new_chat_submitted_at": "",
            "pending_new_chat_delivery_id": "",
            "pending_new_chat_last_turn_id": "",
            "pending_new_chat_last_event_ids": [],
            "pending_new_chat_last_tab_url": "",
            "new_chat_bound_at": "",
            "target_saved_at": saved_at,
            "rotation_pending": False,
            "rotation_previous_conversation_url": "",
            "rotation_started_at": "",
            "bootstrap_seed_delivered_at": "",
            "bootstrap_seed_version": "",
            "bootstrap_seed_digest": "",
            "bootstrap_seed_conversation_url": "",
            # A selecao canonica deriva `pending_new_chat_submitted` tambem do
            # ultimo status de entrega. Se ele continuar como `pending`, armar
            # uma conversa nova ressuscita o turno anterior e bloqueia a inbox.
            "last_delivery_at": "",
            "last_delivery_started_at": "",
            "last_delivery_id": "",
            "last_delivery_status": "",
            "last_submission_evidence": "",
            "last_submission_evidence_raw": {},
            "last_send_selector": "",
            "last_turn_id": "",
            "last_event_ids": [],
            # A janela pertencia ao turno abandonado; deixa-la ativa faz o
            # watcher recarregar a pagina enquanto a nova entrega tenta enviar.
            "auto_reload_active": False,
            "auto_reload_completed_at": saved_at,
            "auto_reload_completed_reason": "new_chat_rearmed",
            "auto_reload_last_error": "",
            "last_error": "",
        },
    )
    return get_web_model_chatgpt_conversation_state(group_id=group_id, actor_id=actor_id)


def prepare_web_model_chatgpt_rotation(
    *, group_id: str, actor_id: str, project_url: str = ""
) -> dict[str, Any]:
    """Stage a fresh project chat while preserving the current binding as fallback."""
    state = read_chatgpt_browser_state(group_id, actor_id)
    conversation_url = _conversation_url_from_tab(state.get("conversation_url"))
    if not conversation_url:
        raise RuntimeError("chatgpt_rotation_requires_bound_conversation")
    requested_project = _project_url_from_tab(project_url)
    if str(project_url or "").strip() and not requested_project:
        raise RuntimeError("chatgpt_project_url_invalid")
    existing_project = (
        _project_url_from_tab(state.get("project_url"))
        or _project_url_from_tab(conversation_url)
    )
    if requested_project and existing_project and not _conversation_belongs_to_project(
        requested_project, existing_project
    ):
        raise RuntimeError("chatgpt_project_mismatch")
    target_project = requested_project or existing_project
    if not target_project:
        raise RuntimeError("chatgpt_project_required; root ChatGPT fallback is disabled")
    if not _conversation_belongs_to_project(conversation_url, target_project):
        raise RuntimeError("chatgpt_conversation_outside_required_project")
    saved_at = utc_now_iso()
    record_chatgpt_browser_state(
        group_id,
        actor_id,
        {
            # Keep the old URL durable until the new /c/... is proven. Delivery
            # selection gives the staged new chat priority while rotation_pending.
            "conversation_url": conversation_url,
            "project_url": target_project,
            "pending_new_chat_bind": True,
            "pending_new_chat_url": target_project,
            "pending_new_chat_bind_started_at": saved_at,
            "pending_new_chat_submitted": False,
            "pending_new_chat_submitted_at": "",
            "pending_new_chat_delivery_id": "",
            "pending_new_chat_last_turn_id": "",
            "pending_new_chat_last_event_ids": [],
            "pending_new_chat_last_tab_url": "",
            "new_chat_bound_at": "",
            "target_saved_at": saved_at,
            "rotation_pending": True,
            "rotation_previous_conversation_url": conversation_url,
            "rotation_started_at": saved_at,
            "bootstrap_seed_delivered_at": "",
            "bootstrap_seed_version": "",
            "bootstrap_seed_digest": "",
            "bootstrap_seed_conversation_url": "",
            "last_delivery_at": "",
            "last_delivery_started_at": "",
            "last_delivery_id": "",
            "last_delivery_status": "",
            "last_submission_evidence": "",
            "last_submission_evidence_raw": {},
            "last_send_selector": "",
            "last_turn_id": "",
            "last_event_ids": [],
            "auto_reload_active": False,
            "auto_reload_completed_at": saved_at,
            "auto_reload_completed_reason": "rotation_staged",
            "auto_reload_last_error": "",
            "last_error": "",
        },
    )
    return get_web_model_chatgpt_conversation_state(group_id=group_id, actor_id=actor_id)


def archive_web_model_chatgpt_conversation(
    *, group_id: str, actor_id: str
) -> dict[str, Any]:
    """Archive the active ChatGPT conversation and arm for a fresh conversation."""
    state = read_chatgpt_browser_state(group_id, actor_id)
    conversation_url = str(state.get("conversation_url") or "").strip()
    target_project = (
        _project_url_from_tab(state.get("project_url"))
        or _project_url_from_tab(conversation_url)
        or _project_url_from_tab(state.get("pending_new_chat_url"))
        or _project_url_from_tab(state.get("last_tab_url"))
    )
    saved_at = utc_now_iso()
    record_chatgpt_browser_state(
        group_id,
        actor_id,
        {
            "conversation_url": "",
            "archived_conversation_url": conversation_url,
            "project_url": target_project,
            "pending_new_chat_bind": True,
            "pending_new_chat_url": target_project,
            "pending_new_chat_bind_started_at": saved_at,
            "pending_new_chat_submitted": False,
            "pending_new_chat_submitted_at": "",
            "pending_new_chat_delivery_id": "",
            "pending_new_chat_last_turn_id": "",
            "pending_new_chat_last_event_ids": [],
            "pending_new_chat_last_tab_url": "",
            "new_chat_bound_at": "",
            "target_saved_at": saved_at,
            "archived_at": saved_at,
            "rotation_pending": False,
            "rotation_previous_conversation_url": "",
            "rotation_started_at": "",
            "last_delivery_at": "",
            "last_delivery_started_at": "",
            "last_delivery_id": "",
            "last_delivery_status": "",
            "last_submission_evidence": "",
            "last_submission_evidence_raw": {},
            "last_send_selector": "",
            "last_turn_id": "",
            "last_event_ids": [],
            "auto_reload_active": False,
            "auto_reload_completed_at": saved_at,
            "auto_reload_completed_reason": "conversation_archived",
            "auto_reload_last_error": "",
            "last_error": "",
        },
    )
    return {
        "ok": True,
        "archived": True,
        "archived_conversation_url": conversation_url,
        "conversation": get_web_model_chatgpt_conversation_state(group_id=group_id, actor_id=actor_id),
    }


def _same_path(left: str | Path, right: str | Path) -> bool:
    try:
        return Path(left).expanduser().resolve() == Path(right).expanduser().resolve()
    except Exception:
        return str(left or "").strip() == str(right or "").strip()


def _age_seconds(ts: str) -> float | None:
    dt = parse_utc_iso(str(ts or "").strip())
    now_dt = parse_utc_iso(utc_now_iso())
    if dt is None or now_dt is None:
        return None
    return max(0.0, (now_dt - dt).total_seconds())


def _stale_starting_surface(surface: dict[str, Any]) -> bool:
    if str((surface or {}).get("state") or "").strip() != "starting":
        return False
    age = _age_seconds(str((surface or {}).get("started_at") or (surface or {}).get("updated_at") or ""))
    return age is not None and age >= _STARTING_STALE_SECONDS


def _close_stale_starting_surface(group_id: str, actor_id: str, surface: dict[str, Any]) -> dict[str, Any]:
    if not _stale_starting_surface(surface):
        return surface
    try:
        _MANAGER.close(key=_session_key(group_id, actor_id))
    except Exception:
        pass
    return _MANAGER.info(key=_session_key(group_id, actor_id))


def _adoptable_shared_browser_state(group_id: str, actor_id: str) -> dict[str, Any]:
    state = read_chatgpt_browser_process_state()
    port = int(state.get("cdp_port") or 0)
    if port <= 0:
        return {}
    expected_profile = chatgpt_browser_profile_dir(group_id, actor_id)
    recorded_profile = str(state.get("profile_dir") or "").strip()
    if recorded_profile and not _same_path(recorded_profile, expected_profile):
        return {}
    if sys.platform.startswith("linux") and not (
        bool(state.get("display_owned"))
        and str(state.get("display_owner") or "").strip() == "cccc_xvfb"
        and str(state.get("display") or "").strip()
    ):
        return {}
    if not _wait_cdp_endpoint(port, timeout_seconds=0.7):
        return {}
    return {**state, "profile_dir": str(expected_profile), "cdp_port": port}


def _ensure_shared_browser_host(
    *,
    group_id: str,
    actor_id: str,
    width: int,
    height: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    with _HOST_WRITE_LOCK:
        return _ensure_shared_browser_host_locked(
            group_id=group_id, actor_id=actor_id, width=width, height=height
        )


def _ensure_shared_browser_host_locked(
    *,
    group_id: str,
    actor_id: str,
    width: int,
    height: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    adopt_state = _adoptable_shared_browser_state(group_id, actor_id)
    if adopt_state:
        return adopt_state, {}

    host = _MANAGER.info(key=_HOST_SESSION_KEY)
    if bool(host.get("active")) and str(host.get("state") or "").strip() == "ready":
        _record_shared_browser_process(group_id, actor_id, host)
        adopt_state = _adoptable_shared_browser_state(group_id, actor_id)
        if adopt_state:
            return adopt_state, host

    if bool(host.get("active")):
        try:
            _MANAGER.close(key=_HOST_SESSION_KEY)
        except Exception:
            pass
    _close_prior_browser_state(group_id, actor_id)
    profile_dir = chatgpt_browser_profile_dir(group_id, actor_id)
    host = _MANAGER.open(
        key=_HOST_SESSION_KEY,
        profile_dir=profile_dir,
        url=CHATGPT_URL,
        width=width,
        height=height,
        headless=False,
        channel_candidates=_CHANNEL_CANDIDATES,
        system_profile_subdir="",
        require_system_browser_cdp=True,
    )
    _record_shared_browser_process(group_id, actor_id, host)
    return _adoptable_shared_browser_state(group_id, actor_id), host


def open_web_model_chatgpt_browser_session(
    *,
    group_id: str,
    actor_id: str,
    width: int,
    height: int,
) -> dict[str, Any]:
    existing = _MANAGER.info(key=_session_key(group_id, actor_id))
    existing = _close_stale_starting_surface(group_id, actor_id, existing)
    if bool(existing.get("active")) and str(existing.get("state") or "").strip() in {"starting", "ready"}:
        _record_projected_browser_state(group_id, actor_id, existing)
        ensure_web_model_browser_recovery_watcher(group_id, actor_id)
        return existing

    profile_dir = chatgpt_browser_profile_dir(group_id, actor_id)
    start_url = _open_url_for_actor(group_id, actor_id)
    adopt_state, host_state = _ensure_shared_browser_host(
        group_id=group_id,
        actor_id=actor_id,
        width=width,
        height=height,
    )
    if not adopt_state:
        failure = dict(host_state or {})
        if not failure:
            failure = {
                "active": False,
                "state": "failed",
                "message": "Shared ChatGPT browser host is unavailable.",
                "error": {"code": "web_model_browser_host_unavailable", "message": "shared browser host unavailable"},
            }
        _record_projected_browser_state(group_id, actor_id, failure)
        return failure
    state = _MANAGER.open(
        key=_session_key(group_id, actor_id),
        profile_dir=profile_dir,
        url=start_url,
        width=width,
        height=height,
        headless=False,
        channel_candidates=_CHANNEL_CANDIDATES,
        system_profile_subdir="",
        require_system_browser_cdp=True,
        existing_cdp_port=int(adopt_state.get("cdp_port") or 0),
        existing_browser_metadata=adopt_state,
        page_tag=_page_tag(group_id, actor_id),
    )
    _record_projected_browser_state(group_id, actor_id, state)
    if bool(state.get("active")) and str(state.get("state") or "").strip() == "ready":
        ensure_web_model_browser_recovery_watcher(group_id, actor_id)
    return state


def get_web_model_chatgpt_browser_session_state(*, group_id: str, actor_id: str) -> dict[str, Any]:
    state = _MANAGER.info(key=_session_key(group_id, actor_id))
    state = _close_stale_starting_surface(group_id, actor_id, state)
    if bool(state.get("active")):
        _record_projected_browser_state(group_id, actor_id, state)
        ensure_web_model_browser_recovery_watcher(group_id, actor_id)
    return state


def schedule_web_model_chatgpt_browser_session_warmup(
    *,
    group_id: str,
    actor_id: str,
    reason: str = "",
    retry_seconds: float = _WARMUP_RETRY_SECONDS,
) -> bool:
    gid = str(group_id or "").strip()
    aid = str(actor_id or "").strip()
    if not gid or not aid:
        return False
    key = _session_key(gid, aid)
    surface = _MANAGER.info(key=key)
    surface = _close_stale_starting_surface(gid, aid, surface)
    if bool(surface.get("active")) and str(surface.get("state") or "").strip() in {"ready", "starting"}:
        _record_projected_browser_state(gid, aid, surface)
        ensure_web_model_browser_recovery_watcher(gid, aid)
        return False
    now = time.monotonic()
    retry_window = max(0.0, float(retry_seconds or 0.0))
    with _WARMUP_LOCK:
        if key in _WARMUP_IN_FLIGHT:
            return False
        last = float(_WARMUP_LAST_ATTEMPT.get(key) or 0.0)
        if retry_window > 0 and now - last < retry_window:
            return False
        _WARMUP_IN_FLIGHT.add(key)
        _WARMUP_LAST_ATTEMPT[key] = now

    def _worker() -> None:
        try:
            with _session_write_lock(gid, aid):
                result = open_web_model_chatgpt_browser_session(
                    group_id=gid,
                    actor_id=aid,
                    width=1366,
                    height=900,
                )
            state = str((result or {}).get("state") or "").strip()
            record_chatgpt_browser_state(
                gid,
                aid,
                {
                    "browser_warmup_at": utc_now_iso(),
                    "browser_warmup_reason": str(reason or ""),
                    "browser_warmup_state": state,
                    "browser_warmup_error": "",
                },
            )
        except Exception as exc:
            record_chatgpt_browser_state(
                gid,
                aid,
                {
                    "browser_warmup_at": utc_now_iso(),
                    "browser_warmup_reason": str(reason or ""),
                    "browser_warmup_state": "failed",
                    "browser_warmup_error": str(exc)[:1200],
                },
            )
        finally:
            with _WARMUP_LOCK:
                _WARMUP_IN_FLIGHT.discard(key)

    threading.Thread(
        target=_worker,
        name=f"cccc-chatgpt-browser-warmup-{gid}-{aid}",
        daemon=True,
    ).start()
    return True


def submit_prompt_via_web_model_chatgpt_browser_session(
    *,
    group_id: str,
    actor_id: str,
    prompt: str,
    target_url: str,
    auto_bind_new_chat: bool,
    delivery_id: str,
    timeout_seconds: float,
    input_timeout_seconds: float = 30.0,
    new_chat_bind_timeout_seconds: float = 20.0,
    attachment_path: str = "",
) -> dict[str, Any]:
    with _session_write_lock(group_id, actor_id):
        return _submit_prompt_via_web_model_chatgpt_browser_session_locked(
            group_id=group_id,
            actor_id=actor_id,
            prompt=prompt,
            target_url=target_url,
            auto_bind_new_chat=auto_bind_new_chat,
            delivery_id=delivery_id,
            timeout_seconds=timeout_seconds,
            input_timeout_seconds=input_timeout_seconds,
            new_chat_bind_timeout_seconds=new_chat_bind_timeout_seconds,
            attachment_path=attachment_path,
        )


def _submit_prompt_via_web_model_chatgpt_browser_session_locked(
    *,
    group_id: str,
    actor_id: str,
    prompt: str,
    target_url: str,
    auto_bind_new_chat: bool,
    delivery_id: str,
    timeout_seconds: float,
    input_timeout_seconds: float = 30.0,
    new_chat_bind_timeout_seconds: float = 20.0,
    attachment_path: str = "",
) -> dict[str, Any]:
    surface = open_web_model_chatgpt_browser_session(
        group_id=group_id,
        actor_id=actor_id,
        width=1366,
        height=900,
    )
    state = str(surface.get("state") or "").strip()
    if state not in {"ready", "starting"}:
        message = str(surface.get("message") or "ChatGPT browser session is not ready").strip()
        raise RuntimeError(message or "ChatGPT browser session is not ready")
    result = _MANAGER.execute(
        key=_session_key(group_id, actor_id),
        kind="chatgpt_submit_prompt",
        payload={
            "prompt": str(prompt or ""),
            "target_url": str(target_url or ""),
            "auto_bind_new_chat": bool(auto_bind_new_chat),
            "delivery_id": str(delivery_id or ""),
            "input_timeout_seconds": float(input_timeout_seconds or 30.0),
            "new_chat_bind_timeout_seconds": float(new_chat_bind_timeout_seconds or 20.0),
            "command_timeout_seconds": float(timeout_seconds or 120.0),
            "attachment_path": str(attachment_path or "").strip(),
        },
        timeout=max(5.0, float(timeout_seconds or 120.0)),
    )
    browser = result.get("browser") if isinstance(result.get("browser"), dict) else {}
    tab_url = str(browser.get("tab_url") or browser.get("conversation_url") or target_url or surface.get("url") or CHATGPT_URL)
    record_chatgpt_browser_process_state(
        {
            "last_tab_url": tab_url,
            "cdp_port": int(browser.get("cdp_port") or (_metadata(surface).get("cdp_port") or 0)),
            "pid": int(browser.get("pid") or (_metadata(surface).get("pid") or 0)),
            "profile_dir": str(browser.get("profile_dir") or chatgpt_browser_profile_dir(group_id, actor_id)),
            "visibility": "projected",
        }
    )
    record_chatgpt_browser_state(
        group_id,
        actor_id,
        {
            "last_tab_url": tab_url,
            **({"conversation_url": str(browser.get("conversation_url") or "")} if str(browser.get("conversation_url") or "").strip() else {}),
        },
    )
    browser_surface = get_web_model_chatgpt_browser_session_state(group_id=group_id, actor_id=actor_id)
    return {
        "ok": True,
        "delivery_id": str(delivery_id or browser.get("delivery_id") or ""),
        "browser": browser,
        "browser_surface": browser_surface,
        "transport": "projected_session",
    }


def _wait_for_chatgpt_browser_readiness(
    group_id: str,
    actor_id: str,
    *,
    timeout_seconds: float,
) -> dict[str, Any]:
    deadline = time.monotonic() + max(1.0, min(float(timeout_seconds or 12.0), 15.0))
    last: dict[str, Any] = {}
    while True:
        last = chatgpt_browser_session_status(group_id, actor_id)
        if bool(last.get("ready")) or bool(last.get("rate_limited")):
            return last
        if time.monotonic() >= deadline:
            return last
        time.sleep(0.5)


def reload_web_model_chatgpt_browser_session(
    *,
    group_id: str,
    actor_id: str,
    target_url: str = "",
    timeout_seconds: float = 35.0,
) -> dict[str, Any]:
    session_lock = _session_write_lock(group_id, actor_id)
    acquired = session_lock.acquire(blocking=False)
    if not acquired:
        return {
            "ok": False,
            "error": "browser_delivery_in_progress",
            "browser_surface": _MANAGER.info(key=_session_key(group_id, actor_id)),
        }
    try:
        return _reload_web_model_chatgpt_browser_session_locked(
            group_id=group_id,
            actor_id=actor_id,
            target_url=target_url,
            timeout_seconds=timeout_seconds,
        )
    finally:
        session_lock.release()


def _reload_web_model_chatgpt_browser_session_locked(
    *,
    group_id: str,
    actor_id: str,
    target_url: str = "",
    timeout_seconds: float = 35.0,
) -> dict[str, Any]:
    surface = _MANAGER.info(key=_session_key(group_id, actor_id))
    surface = _close_stale_starting_surface(group_id, actor_id, surface)
    state = str(surface.get("state") or "").strip()
    if not bool(surface.get("active")) or state not in {"ready", "starting"}:
        return {
            "ok": False,
            "error": "projected_session_not_active",
            "browser_surface": surface,
        }
    normalized_target = _normalize_chatgpt_url(target_url)
    before_url = str(surface.get("url") or "")
    if normalized_target and _normalize_chatgpt_url(before_url) != normalized_target:
        kind = "navigate"
        payload = {"url": normalized_target}
        action = "goto_target"
    else:
        kind = "refresh"
        payload = {}
        action = "reload"
    try:
        _MANAGER.execute(
            key=_session_key(group_id, actor_id),
            kind=kind,
            payload=payload,
            timeout=max(5.0, float(timeout_seconds or 35.0)),
        )
    except Exception as exc:
        # Playwright can close the projected page/context while a refresh is in
        # flight. Reusing that runtime leaves the actor lane permanently
        # non-ready (TargetClosedError). Rebuild only this projected actor
        # session over the shared authenticated browser host and retry by
        # reopening the durable conversation/project target.
        try:
            _MANAGER.close(key=_session_key(group_id, actor_id))
        except Exception:
            pass
        reopened = open_web_model_chatgpt_browser_session(
            group_id=group_id,
            actor_id=actor_id,
            width=1366,
            height=900,
        )
        reopened_state = str((reopened or {}).get("state") or "").strip()
        if reopened_state not in {"ready", "starting"}:
            return {
                "ok": False,
                "error": "projected_session_reload_recovery_failed",
                "detail": str(exc)[:1200],
                "browser_surface": reopened,
            }
        readiness = _wait_for_chatgpt_browser_readiness(
            group_id, actor_id, timeout_seconds=min(float(timeout_seconds or 35.0), 12.0)
        )
        if not bool(readiness.get("ready")) and not bool(readiness.get("rate_limited")):
            return {
                "ok": False,
                "error": "browser_not_ready_after_reload_recovery",
                "detail": str(exc)[:1200],
                "browser_surface": reopened,
                "readiness": readiness,
            }
        after = _MANAGER.info(key=_session_key(group_id, actor_id))
        _record_projected_browser_state(group_id, actor_id, after)
        return {
            "ok": True,
            "action": "reopen_after_reload_failure",
            "recovered": True,
            "before_url": before_url,
            "after_url": str(after.get("url") or normalized_target or before_url),
            "browser_surface": after,
        }
    readiness = _wait_for_chatgpt_browser_readiness(
        group_id, actor_id, timeout_seconds=min(float(timeout_seconds or 35.0), 12.0)
    )
    if not bool(readiness.get("ready")) and not bool(readiness.get("rate_limited")):
        try:
            _MANAGER.close(key=_session_key(group_id, actor_id))
        except Exception:
            pass
        reopened = open_web_model_chatgpt_browser_session(
            group_id=group_id,
            actor_id=actor_id,
            width=1366,
            height=900,
        )
        reopened_state = str((reopened or {}).get("state") or "").strip()
        if reopened_state in {"ready", "starting"}:
            recovery_readiness = _wait_for_chatgpt_browser_readiness(
                group_id, actor_id, timeout_seconds=min(float(timeout_seconds or 35.0), 12.0)
            )
            if bool(recovery_readiness.get("ready")) or bool(recovery_readiness.get("rate_limited")):
                after = _MANAGER.info(key=_session_key(group_id, actor_id))
                _record_projected_browser_state(group_id, actor_id, after)
                return {
                    "ok": True,
                    "action": "reopen_after_not_ready",
                    "recovered": True,
                    "before_url": before_url,
                    "after_url": str(after.get("url") or normalized_target or before_url),
                    "browser_surface": after,
                    "readiness": recovery_readiness,
                }
        after = _MANAGER.info(key=_session_key(group_id, actor_id))
        _record_projected_browser_state(group_id, actor_id, after)
        return {
            "ok": False,
            "error": "browser_not_ready_after_reload",
            "browser_surface": after,
            "readiness": readiness,
        }
    after = _MANAGER.info(key=_session_key(group_id, actor_id))
    _record_projected_browser_state(group_id, actor_id, after)
    return {
        "ok": True,
        "action": action,
        "before_url": before_url,
        "after_url": str(after.get("url") or normalized_target or before_url),
        "browser_surface": after,
    }


def close_web_model_chatgpt_browser_session(*, group_id: str, actor_id: str) -> dict[str, Any]:
    """Close only one actor tab/session while preserving the shared browser host."""
    stop_web_model_browser_recovery_watcher(group_id, actor_id)
    return _MANAGER.close(key=_session_key(group_id, actor_id))


def clear_web_model_chatgpt_browser_actor_runtime(*, group_id: str, actor_id: str) -> None:
    """Drop one actor tab/binding state while keeping the shared ChatGPT host alive."""
    stop_web_model_browser_recovery_watcher(group_id, actor_id)
    try:
        _MANAGER.close(key=_session_key(group_id, actor_id))
    except Exception:
        pass
    reset_chatgpt_browser_actor_runtime_state(group_id, actor_id)


def close_all_web_model_chatgpt_browser_sessions() -> None:
    stop_all_web_model_browser_recovery_watchers()
    _MANAGER.close_all()
    try:
        close_chatgpt_browser_session("", "")
    except Exception:
        pass


def can_attach_web_model_chatgpt_browser_socket(*, group_id: str, actor_id: str):
    _close_stale_starting_surface(group_id, actor_id, _MANAGER.info(key=_session_key(group_id, actor_id)))
    return _MANAGER.can_attach(key=_session_key(group_id, actor_id))


def attach_web_model_chatgpt_browser_socket(*, group_id: str, actor_id: str, sock, viewer_mode: str = "auto") -> bool:
    return _MANAGER.attach_socket_with_mode(key=_session_key(group_id, actor_id), sock=sock, viewer_mode=viewer_mode)


def can_attach_web_model_chatgpt_browser_vnc_socket(*, group_id: str, actor_id: str):
    _close_stale_starting_surface(group_id, actor_id, _MANAGER.info(key=_session_key(group_id, actor_id)))
    return _MANAGER.can_attach_vnc(key=_session_key(group_id, actor_id))


def attach_web_model_chatgpt_browser_vnc_socket(*, group_id: str, actor_id: str, sock) -> bool:
    return _MANAGER.attach_vnc_socket(key=_session_key(group_id, actor_id), sock=sock)

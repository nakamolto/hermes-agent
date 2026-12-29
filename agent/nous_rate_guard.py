"""Cross-session rate limit guard for Nous Portal.

Writes rate limit state to a shared file so all sessions (CLI, gateway, cron,
auxiliary) can check whether Nous Portal is currently rate-limited before making
requests. Without it each 429 fans out into up to 9 calls per turn (3 SDK
retries x 3 Hermes retries), all counted against RPH.
"""

from __future__ import annotations

import contextlib
import enum
import json
import logging
import os
import re
import stat
import time
from dataclasses import dataclass
from typing import Any, Mapping, Optional
from utils import atomic_write_text
from agent.plan_limits import cached_pricing, is_free
from agent.retry_utils import parse_retry_after_seconds
from agent.rate_limit_tracker import (
    _BUCKET_TAGS, _fmt_seconds, _safe_float, _safe_int, has_rate_limit_headers, lower_headers,
)
from hermes_cli.auth_constants import _decode_jwt_claims

logger = logging.getLogger(__name__)

# How long a 429 record or a clear waits for the state lock before giving up its write (readers never wait).
_STATE_LOCK_TIMEOUT_S = 2.0
# Reset windows shorter than this are transient upstream jitter, not a quota
# exhaustion worth a cross-session breaker trip.
_MIN_RESET_FOR_BREAKER_SECONDS = 60.0
# The welcome tier's structured ``rate_limited`` refusal: a reset at or above this is an exhausted
# allowance (stop, tell the user when it refreshes and that signing in lifts it); below it the
# turn simply waits it out. The gateway's fairshare bucket names honest resets from a few seconds
# up to a minute, so the split sits where a quiet wait stops being quiet.
WELCOME_LONG_WAIT_SECONDS = 20.0

format_remaining = _fmt_seconds


def _state_path(*, anonymous: bool = False) -> str:
    """Path to the Nous rate limit state file."""
    try:
        from hermes_constants import get_hermes_home
        base = get_hermes_home()
    except ImportError:
        base = os.path.join(os.path.expanduser("~"), ".hermes")
    # Signing in must not inherit the anonymous allowance's cooldown (or clear it for
    # another anonymous session). Keep the existing named-account file unchanged.
    return os.path.join(base, "rate_limits", "nous-anonymous.json" if anonymous else "nous.json")


class _Lock(enum.Enum):
    """What :func:`_state_lock` got. Only ``HELD`` may change the state file."""
    HELD = "held"  # this process holds the gate
    BUSY = "busy"  # a live holder, or one whose death cannot be proven or that cannot be taken over
    UNUSABLE = "unusable"  # no gate can be made here (state directory not writable, disk full): nothing is written


# The gate is ``<state>.gate``: a directory holding exactly one empty file, named by its holder. It is the one
# serialization point for every change to the state file (record, clear, a reader's correction). Making a directory
# needs only what writing the state file needs (a writable ``rate_limits``), so it works where flock does not (ENOLCK)
# and no sibling file's permissions can lock a writer out, or let one past a live holder. Nothing is ever opened for
# reading or followed through a symlink, and no permission is ever changed.
_NOT_HELD = {_Lock.BUSY: "its state file is locked by another process",
             _Lock.UNUSABLE: "its state directory is not writable"}
_HOLDER_RE = re.compile(r"^holder_pid(\d+)_ns(\d+|x)_st(\d+|x)_([0-9a-f]{16})$")
_GATE_POLL_S = 0.05
_OWN_START: dict[int, Optional[str]] = {}  # by pid: a forked child is another process


def _process_start(pid: int) -> Optional[str]:
    # Never mix boot-relative ticks with an epoch estimate if /proc becomes unreadable.
    import sys
    if sys.platform.startswith("linux"):
        from hermes_cli._subprocess_compat import process_start_time_stdlib
        start = process_start_time_stdlib(pid)
    else:
        from gateway.status import get_process_start_time
        start = get_process_start_time(pid)
    return str(start) if start is not None else None


def _holder_name() -> str:
    """A fresh holder name for this acquisition: pid, pid namespace and start time (to judge it dead later), and a
    random token, so a name is never reused and a takeover renames exactly the holder it judged."""
    from process_identity import pid_namespace_id
    pid = os.getpid()
    if pid not in _OWN_START:
        _OWN_START[pid] = _process_start(pid)
    return f"holder_pid{pid}_ns{pid_namespace_id() or 'x'}_st{_OWN_START[pid] or 'x'}_{os.urandom(8).hex()}"


def _holder_is_dead(name: str) -> bool:
    """True only on proof: the holder's pid is gone in this pid namespace, or it now names another process (a
    different start time: pid reuse, a reboot, the same pid in a restarted container). A foreign or unknown
    namespace, or a probe that cannot decide, keeps the holder live."""
    from process_identity import holder_pid_checkable, holder_process_is_dead
    match = _HOLDER_RE.match(name)
    if match is None:
        return False
    pid, ns, start = int(match.group(1)), match.group(2), match.group(3)
    holder = f"pid={pid}" + ("" if ns == "x" else f":pidns={ns}")
    if not holder_pid_checkable(holder):
        return False
    if pid != os.getpid() and holder_process_is_dead(holder):
        return True
    current = _process_start(pid)
    return start != "x" and current is not None and current != start


def _gate_fd(gate: str) -> Optional[int]:
    """The gate directory, opened without following a symlink, where the platform can do directory-relative calls;
    None elsewhere (Windows), where paths are used."""
    if os.listdir not in os.supports_fd or os.rename not in os.supports_dir_fd:
        return None
    return os.open(gate, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0))


def _try_gate(gate: str, name: str) -> _Lock:
    """One attempt, never waits. Install: a private directory already holding our name is renamed onto the gate path,
    which fails while a gate exists. Takeover: a provably dead holder's own file is renamed to ours inside the gate:
    one taker wins, the gate never disappears or empties meanwhile, and a holder that replaced it is never touched."""
    parent = os.path.dirname(gate)
    staging = os.path.join(parent, f".{os.path.basename(gate)}.{name}")
    try:
        os.makedirs(parent, exist_ok=True)
        os.mkdir(staging)
        open(os.path.join(staging, name), "xb").close()  # windows-footgun: ok (binary, empty)
    except OSError:
        logger.debug("Nous rate limit state gate cannot be made in %s", parent, exc_info=True)
        _remove_gate_dir(staging, name)
        return _Lock.UNUSABLE
    try:
        os.rename(staging, gate)
        return _Lock.HELD
    except OSError:
        pass  # a gate is there (or the rename's answer was lost): look at it
    finally:
        _remove_gate_dir(staging, name)
    try:
        if not stat.S_ISDIR(os.lstat(gate).st_mode):
            logger.warning("Nous rate limit state gate %s is not a directory; remove it", gate)
            return _Lock.BUSY
        fd = _gate_fd(gate)
    except FileNotFoundError:
        return _Lock.BUSY  # released meanwhile: the next attempt installs
    except OSError:
        logger.debug("Nous rate limit state gate %s unreadable", gate, exc_info=True)
        return _Lock.BUSY
    try:
        entries = os.listdir(gate if fd is None else fd)
        if name in entries:
            return _Lock.HELD  # our rename went through after all
        if not entries:  # only a platform that cannot rename onto an empty directory (Windows) gets here
            with contextlib.suppress(OSError):
                os.rmdir(gate)  # removes nothing but an empty directory
            return _Lock.BUSY
        if len(entries) != 1 or not _holder_is_dead(entries[0]):
            return _Lock.BUSY
        dead = entries[0]
        try:
            if fd is None:
                os.rename(os.path.join(gate, dead), os.path.join(gate, name))
            else:
                os.rename(dead, name, src_dir_fd=fd, dst_dir_fd=fd)
        except FileNotFoundError:
            return _Lock.BUSY  # another process took it over first
        except OSError:
            logger.warning("Nous rate limit state gate %s was left by a process that is gone (%s), but this user "
                           "cannot take it over; remove it", gate, dead, exc_info=True)
            return _Lock.BUSY
        logger.info("Nous rate limit state gate taken over from a process that is gone (%s)", dead)
        return _Lock.HELD
    except OSError:
        logger.debug("Nous rate limit state gate %s unreadable", gate, exc_info=True)
        return _Lock.BUSY
    finally:
        if fd is not None:
            os.close(fd)


def _remove_gate_dir(path: str, name: str) -> None:
    """Remove our own file and then the directory, which only goes when nothing else is in it."""
    with contextlib.suppress(OSError):
        os.unlink(os.path.join(path, name))
    with contextlib.suppress(OSError):
        os.rmdir(path)


@contextlib.contextmanager
def _state_lock(path: str, *, timeout: float):
    """Hold the state file's gate; yields a :class:`_Lock`.

    The one ownership rule for the state file: only the gate's holder writes or removes it. A caller that met a holder
    for ``timeout`` (0 tries once and never waits) changes nothing, so a holder that stalls mid-correction (a paused
    process) can never be overwritten, nor overwrite a state it did not re-read under the gate. A holder that died is
    taken over once its death is proven; one whose death cannot be proven (another pid namespace) keeps the gate."""
    gate, name = f"{path}.gate", _holder_name()
    deadline = time.monotonic() + timeout
    while (got := _try_gate(gate, name)) is _Lock.BUSY and time.monotonic() < deadline:
        time.sleep(_GATE_POLL_S)
    try:
        yield got
    finally:
        if got is _Lock.HELD:
            _remove_gate_dir(gate, name)


def _load_state(path: str) -> Optional[dict]:
    with open(path, encoding="utf-8-sig") as f:
        state = json.load(f)
    return state if isinstance(state, dict) else None


def _phase(state: dict, now: float) -> tuple[str, float]:
    """``active``, ``expired`` or ``skewed`` (more time left than the whole recorded wait: the clock was stepped back
    since), with the recorded wait."""
    reset_at = state.get("reset_at", 0)
    window = (_safe_float(state.get("reset_seconds"), 0.0)
              or reset_at - _safe_float(state.get("recorded_at"), 0.0))
    if 0 < window < reset_at - now:
        return "skewed", window
    return ("active" if reset_at > now else "expired"), window


@dataclass(frozen=True)
class NousCooldown:
    reset_at: float
    org_id: Optional[str] = None
    billing_url: Optional[str] = None
    # The free tier's lifetime allowance is spent (``free_trial_used``): the copy says so, not "wait".
    trial_used: bool = False

    def free_plan_fields(self, agent: Any) -> dict:
        if not self.org_id or _request_org(agent) != self.org_id or not _free_model(agent):
            return {}
        return {"free_plan_limit": {"org_id": self.org_id, "billing_url": self.billing_url},
                "failure_resets_at": self.reset_at}


def _request_org(agent: Any) -> Optional[str]:
    key = getattr(agent, "api_key", None)
    claims = _decode_jwt_claims(key)
    if not claims.get("sub") or claims.get("account_tier") == "anonymous":
        return None
    org = claims.get("org_id")
    if not org:
        # Older invoke tokens omit the org. Only the *same* stored login may supply it.
        from hermes_cli.anon_auth import current_nous_state
        state = current_nous_state() or {}
        org = state.get("org_id") if state.get("access_token") == key else None
    return org if isinstance(org, str) and org else None


def on_chatgpt_plan(api_key: Any, model: Optional[str]) -> bool:
    """The gateway runs *model* on the user's linked ChatGPT plan, which no Nous limit applies to."""
    return (model or "").startswith("openai/") and _decode_jwt_claims(api_key).get("openai_token_sharing") is True


def _free_model(agent: Any) -> bool:
    model = getattr(agent, "model", "") or ""
    return model.endswith(":free") or is_free(model, cached_pricing())


def _free_plan_fields(agent: Any) -> dict:
    """The request org and the live subscription must agree. Credit balance/paid_access is not a plan."""
    from agent.subscription_view import build_subscription_state, subscription_manage_url

    org = _request_org(agent)
    if not org or not _free_model(agent):
        return {}
    state = build_subscription_state()
    if state.org_id != org or state.paid_plan is not False:
        return {}
    return {"org_id": org, "billing_url": subscription_manage_url(state)}


def _parse_reset_seconds(headers: Optional[Mapping[str, str]]) -> Optional[float]:
    """Best reset estimate (seconds from now) from hourly, per-minute, then retry-after headers."""
    lowered = lower_headers(headers)
    for key in ("x-ratelimit-reset-requests-1h", "x-ratelimit-reset-requests"):
        val = _safe_float(lowered.get(key), 0.0)
        if val > 0:
            return val
    retry_after = parse_retry_after_seconds(lowered.get("retry-after"))
    return retry_after if retry_after else None


def record_turn_rate_limit(agent: Any, headers: Optional[Mapping[str, str]], context: dict,
                           classified: Any, anonymous: bool) -> None:
    # Last-known state can trip the breaker, but only this 429's own exhausted bucket proves
    # it wasn't an upstream capacity failure. Don't schedule against a healthy bucket's reset.
    plan = {}
    if not anonymous and getattr(classified, "status_code", None) == 429:
        wait = max((reset for remaining, reset in _parse_buckets_from_headers(headers).values()
                    if _is_exhausted(remaining, reset)), default=None)
        if wait:
            reset_at = time.time() + wait
            try:
                plan = _free_plan_fields(agent)
            except Exception:
                logger.debug("Free subscription lookup unavailable", exc_info=True)
            if plan:
                # The classifier reads a Retry-After/body wait, not unrelated per-bucket headers.
                explicit = _safe_float(classified.error_context.get("reset_at"), 0.0)
                context = {**context, "reset_at": max(reset_at, explicit)}
    record_nous_rate_limit(headers=headers, error_context=context, anonymous=anonymous, free_plan=plan)


def record_nous_rate_limit(
    *, headers: Optional[Mapping[str, str]] = None, error_context: Optional[dict[str, Any]] = None,
    default_cooldown: float = 300.0,
    anonymous: bool = False,
    free_plan: Optional[dict] = None,
) -> None:
    """Record that Nous Portal is rate-limited in the shared state file.

    Reset time comes from ``error_context["reset_at"]`` (the 429 body's own wait), then headers, then
    ``default_cooldown``. The body wins: a welcome-tier refusal says when to retry (410 s), while the
    hourly bucket's reset header is that window's end (about an hour) even with requests left in it.
    """
    now = time.time()
    reset_at = None
    if isinstance(error_context, dict):
        ctx_reset = error_context.get("reset_at")
        if isinstance(ctx_reset, (int, float)) and ctx_reset > now:
            reset_at = float(ctx_reset)
    if reset_at is None and (delay := _parse_reset_seconds(headers)) is not None:
        reset_at = now + delay
    if reset_at is None:
        reset_at = now + default_cooldown

    state = dict(free_plan or {})
    refusal = error_context.get("welcome_refusal") if isinstance(error_context, dict) else None
    if anonymous and isinstance(refusal, dict) and refusal.get("reason") == "free_trial_used":
        state["trial_used"] = True
    with _state_lock(_state_path(anonymous=anonymous), timeout=_STATE_LOCK_TIMEOUT_S) as lock:
        saved = lock is _Lock.HELD and _save_window(state, now=now, reset_at=reset_at, anonymous=anonymous)
    if lock is not _Lock.HELD:  # the next 429 records it again
        logger.warning("Nous rate limit not recorded: %s", _NOT_HELD[lock])
    elif saved:
        logger.info("Nous rate limit recorded: resets in %.0fs (at %.0f)", reset_at - now, reset_at)


def _save_window(state: dict, *, now: float, reset_at: float, anonymous: bool) -> bool:
    """Stamp the wait [now, reset_at] onto *state* and publish it (the caller holds :func:`_state_lock`); False
    when it could not be written."""
    state.update(reset_at=reset_at, recorded_at=now, reset_seconds=reset_at - now)
    try:
        atomic_write_text(_state_path(anonymous=anonymous), json.dumps(state))
        return True
    except Exception:
        logger.debug("Failed to write Nous rate limit state", exc_info=True)
        return False


def active_nous_cooldown(*, anonymous: bool = False) -> Optional[NousCooldown]:
    """Active cooldown; old files have no plan attribution and retain plain rate-limit recovery.

    More time left than the whole recorded wait means the clock was stepped back since. The wait then
    restarts from now, on disk: a bound applied only here would start over on every read. An expired
    state is removed, and so is one whose re-anchored wait cannot be saved (the next 429 records it
    again). Both corrections re-read the state under :func:`_state_lock` and act on that, so a clear or
    a newer 429 committed since the first read stands. The lock is tried once and never waited for
    (this read runs on event loops, via auxiliary client resolution). Without it (busy, or no gate)
    this read changes nothing and answers from the file as it is now, so a 429 published since the
    first read counts, and a skewed wait keeps its stored, longer deadline until a holder moves it.
    """
    path = _state_path(anonymous=anonymous)
    try:
        state = _load_state(path)
        if state is None:
            return None
        if _phase(state, time.time())[0] != "active":
            with _state_lock(path, timeout=0) as lock:
                if (state := _load_state(path)) is None:
                    return None
                now = time.time()
                phase, window = _phase(state, now)
                if lock is not _Lock.HELD:
                    if phase == "expired":
                        return None
                elif phase == "expired" or (phase == "skewed" and not _save_window(
                        state, now=now, reset_at=now + window, anonymous=anonymous)):
                    with contextlib.suppress(OSError):
                        os.unlink(path)
                    return None
        return NousCooldown(state["reset_at"], state.get("org_id"), state.get("billing_url"),
                            state.get("trial_used") is True)
    except (OSError, json.JSONDecodeError, TypeError):
        return None


def nous_rate_limit_remaining(*, anonymous: bool = False) -> Optional[float]:
    cooldown = active_nous_cooldown(anonymous=anonymous)
    return cooldown.reset_at - time.time() if cooldown else None


def clear_upgraded_free_plan_limit(org_id: str) -> None:
    cooldown = active_nous_cooldown()
    if cooldown and cooldown.org_id == org_id:
        clear_nous_rate_limit()


def clear_nous_rate_limit(*, anonymous: bool = False) -> None:
    """Clear the rate limit state (e.g., after a successful Nous request)."""
    path = _state_path(anonymous=anonymous)
    if not os.path.lexists(path):
        return  # the usual case after a successful request: nothing to clear, no lock to take
    try:
        with _state_lock(path, timeout=_STATE_LOCK_TIMEOUT_S) as lock:
            if lock is _Lock.HELD:
                os.unlink(path)
        if lock is not _Lock.HELD:  # the cooldown stays until its own reset, or the next clear
            logger.warning("Nous rate limit not cleared: %s", _NOT_HELD[lock])
    except FileNotFoundError:
        pass
    except OSError as exc:
        logger.debug("Failed to clear Nous rate limit state: %s", exc)


def _is_exhausted(remaining: Optional[int], reset: Optional[float]) -> bool:
    """remaining == 0 AND a reset window long enough to be a real quota exhaustion."""
    return (
        remaining is not None
        and remaining <= 0
        and reset is not None
        and reset >= _MIN_RESET_FOR_BREAKER_SECONDS
    )


def is_genuine_nous_rate_limit(
    *, headers: Optional[Mapping[str, str]] = None, last_known_state: Optional[Any] = None,
) -> bool:
    """Decide whether a 429 from Nous Portal is a real account rate limit.

    Nous multiplexes upstream providers behind one key, so a 429 may be one
    upstream model out of capacity (clears in seconds) rather than our quota;
    tripping the breaker on that would block every Nous model for minutes.
    Only an exhausted bucket (remaining == 0 with reset >= 60s) in the 429's
    own headers, or in the last-known-good ``RateLimitState``, is genuine.
    """
    if _has_exhausted_bucket(_parse_buckets_from_headers(headers)):
        return True
    return last_known_state is not None and _has_exhausted_bucket_in_object(last_known_state)


def is_long_welcome_rate_limit(error_context: Any) -> bool:
    """True for a Nous welcome-tier ``rate_limited`` refusal whose reset is long enough to be an
    exhausted allowance (``WELCOME_LONG_WAIT_SECONDS``), as parsed into ``error_context``
    (``welcome_refusal`` from ``hermes_cli.anon_auth.parse_welcome_refusal``). Capacity refusals
    (``at_capacity`` / ``admission_closed``) are never this: they are retried in place."""
    if not isinstance(error_context, dict):
        return False
    refusal = error_context.get("welcome_refusal")
    if isinstance(refusal, dict) and refusal.get("reason") == "free_trial_used":
        return True  # a spent trial never refills, whatever the wait
    if not isinstance(refusal, dict) or refusal.get("reason") != "rate_limited":
        return False
    return _safe_float(refusal.get("retry_after"), 0.0) >= WELCOME_LONG_WAIT_SECONDS


def welcome_refusal_from_headers(
    headers: Optional[Mapping[str, str]], *, body_wait: Optional[float] = None,
) -> dict[str, Any]:
    """A free-tier 429 that carried no structured ``reason``, read from its headers (else the wait
    its body named) into the ``parse_welcome_refusal`` shape. Long wait or an empty bucket =
    ``rate_limited``; a short or unexplained one = ``at_capacity``. A missing wait stays 0 so the
    breaker never trips on a guess."""
    buckets = _parse_buckets_from_headers(headers).values()
    # Only an empty bucket's reset is a wait; a healthy bucket's reset is just its window end.
    exhausted_wait = max((reset for remaining, reset in buckets
                          if remaining is not None and remaining <= 0 and (reset or 0) > 0), default=None)
    wait = (exhausted_wait or parse_retry_after_seconds(lower_headers(headers).get("retry-after"))
            or body_wait or 0.0)
    empty = any(remaining is not None and remaining <= 0 for remaining, _reset in buckets)
    reason = "rate_limited" if wait >= WELCOME_LONG_WAIT_SECONDS or empty else "at_capacity"
    return {"reason": reason, "retry_after": max(0, int(wait)), "alternates": [], "upgrade_url": ""}


def _parse_buckets_from_headers(
    headers: Optional[Mapping[str, str]],
) -> dict[str, tuple[Optional[int], Optional[float]]]:
    """(remaining, reset_seconds) per bucket from x-ratelimit-* headers ({} if none)."""
    lowered = lower_headers(headers)
    if not has_rate_limit_headers(lowered):
        return {}
    result: dict[str, tuple[Optional[int], Optional[float]]] = {}
    for _attr, tag in _BUCKET_TAGS:
        remaining = _safe_int(lowered.get(f"x-ratelimit-remaining-{tag}"), None)
        reset = _safe_float(lowered.get(f"x-ratelimit-reset-{tag}"), None)
        if remaining is not None or reset is not None:
            result[tag] = (remaining, reset)
    return result


def _has_exhausted_bucket(buckets: Mapping[str, tuple[Optional[int], Optional[float]]]) -> bool:
    return any(_is_exhausted(remaining, reset) for remaining, reset in buckets.values())


def _has_exhausted_bucket_in_object(state: Any) -> bool:
    """Check a RateLimitState-like object (duck-typed; missing attrs are skipped)."""
    for attr, _tag in _BUCKET_TAGS:
        bucket = getattr(state, attr, None)
        if bucket is None or (getattr(bucket, "limit", 0) or 0) <= 0:
            continue
        remaining = getattr(bucket, "remaining", 0) or 0
        reset = getattr(bucket, "remaining_seconds_now", None)
        if reset is None:
            reset = getattr(bucket, "reset_seconds", 0.0) or 0.0
        if _is_exhausted(remaining, reset):
            return True
    return False

"""Cross-session cooldowns through clock changes, contention and owner loss."""

import contextlib
import json
import logging
import os
import threading
from types import SimpleNamespace

import pytest

from tests.agent.nous_rate_fixtures import isolated_rate_guard
from tests.hermes_cli.anon_portal import make_jwt

rate_guard_env_fixture = pytest.fixture(name="rate_guard_env")(isolated_rate_guard)


class TestCooldownAcrossClockSteps:
    """A cooldown stamped while the host clock was fast must neither outlast its own window once the
    clock is corrected, nor restart that window on every read."""

    REAL = 1_800_000_000.0

    @pytest.fixture
    def wall(self, rate_guard_env, monkeypatch):
        from agent import nous_rate_guard

        clock = SimpleNamespace(now=self.REAL)
        monkeypatch.setattr(nous_rate_guard.time, "time", lambda: clock.now)
        return clock

    @staticmethod
    def _rewrite(path, **changes):
        with open(path, encoding="utf-8-sig") as f:
            state = {**json.load(f), **changes}
        with open(path, "w", encoding="utf-8") as f:
            json.dump({k: v for k, v in state.items() if v is not None}, f)

    @pytest.mark.parametrize("dropped", [(), ("recorded_at",), ("reset_seconds",)],
                             ids=["full", "no-recorded-at", "no-reset-seconds"])
    @pytest.mark.parametrize("anonymous", [False, True], ids=["named", "anonymous"])
    def test_a_corrected_clock_leaves_one_window_that_then_ends(self, wall, anonymous, dropped):
        from agent import nous_rate_guard as guard

        wall.now = self.REAL + 86400
        plan = {} if anonymous else {"org_id": "org-1", "billing_url": "https://portal.test/billing"}
        guard.record_nous_rate_limit(anonymous=anonymous, free_plan=plan, error_context={
            "reset_at": wall.now + 300, "welcome_refusal": {"reason": "free_trial_used"}})
        path = guard._state_path(anonymous=anonymous)
        self._rewrite(path, **dict.fromkeys(dropped))

        wall.now = self.REAL
        assert guard.nous_rate_limit_remaining(anonymous=anonymous) == 300
        wall.now = self.REAL + 299  # a later reader counts the same window down
        cooldown = guard.active_nous_cooldown(anonymous=anonymous)
        assert cooldown == guard.NousCooldown(self.REAL + 300, plan.get("org_id"), plan.get("billing_url"),
                                              trial_used=anonymous)
        if not anonymous:
            agent = SimpleNamespace(api_key=make_jwt(account_tier="free", org_id="org-1"), model="m:free")
            assert cooldown.free_plan_fields(agent) == {"free_plan_limit": plan, "failure_resets_at": self.REAL + 300}

        wall.now = self.REAL + 301
        assert guard.active_nous_cooldown(anonymous=anonymous) is None
        assert not os.path.exists(path)

    def test_a_cooldown_that_cannot_be_moved_is_dropped(self, wall, monkeypatch):
        """Keeping it would answer "300 s left" on every read until the clock caught up."""
        from agent import nous_rate_guard as guard

        wall.now = self.REAL + 86400
        guard.record_nous_rate_limit()
        wall.now = self.REAL

        def disk_full(*_args, **_kwargs):
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(guard, "atomic_write_text", disk_full)
        assert guard.active_nous_cooldown() is None
        assert not os.path.exists(guard._state_path())

    @pytest.mark.parametrize("elapsed,step_back", [(0, 0), (100, 0), (299, 0), (100, 50), (299, 299)])
    def test_a_wait_within_its_window_is_left_alone(self, wall, elapsed, step_back):
        from agent import nous_rate_guard as guard

        guard.record_nous_rate_limit()
        wall.now = self.REAL + elapsed - step_back
        with open(guard._state_path(), encoding="utf-8-sig") as f:
            before = f.read()
        assert guard.active_nous_cooldown().reset_at == self.REAL + 300
        with open(guard._state_path(), encoding="utf-8-sig") as f:
            assert f.read() == before

        wall.now = self.REAL + 300
        assert guard.active_nous_cooldown() is None
        assert not os.path.exists(guard._state_path())

    def test_a_file_with_no_window_keeps_its_deadline(self, wall):
        from agent import nous_rate_guard as guard

        guard.record_nous_rate_limit()
        self._rewrite(guard._state_path(), recorded_at=None, reset_seconds=None)
        assert guard.nous_rate_limit_remaining() == 300
        wall.now = self.REAL + 301
        assert guard.nous_rate_limit_remaining() is None

    @staticmethod
    def _after_first_read(monkeypatch, action):
        """Run *action* (another session) right after the reader's first read of the state file."""
        from agent import nous_rate_guard as guard

        real_load, reads = json.load, []

        def load(fp, *args, **kwargs):
            state = real_load(fp, *args, **kwargs)
            reads.append(state)
            if len(reads) == 1:
                action()
            return state

        monkeypatch.setattr(guard.json, "load", load)

    @pytest.mark.parametrize("phase", ["skewed", "expired"])
    def test_a_clear_committed_after_the_read_stays_cleared(self, wall, monkeypatch, phase):
        from agent import nous_rate_guard as guard

        wall.now = self.REAL + (86400 if phase == "skewed" else 0)
        guard.record_nous_rate_limit()
        wall.now = self.REAL + (0 if phase == "skewed" else 301)
        self._after_first_read(monkeypatch, guard.clear_nous_rate_limit)
        assert guard.active_nous_cooldown() is None
        assert not os.path.exists(guard._state_path())

    @pytest.mark.parametrize("phase", ["skewed", "expired"])
    def test_a_newer_429_committed_after_the_read_is_kept(self, wall, monkeypatch, phase):
        from agent import nous_rate_guard as guard

        wall.now = self.REAL + (86400 if phase == "skewed" else 0)
        guard.record_nous_rate_limit()
        wall.now = self.REAL + (0 if phase == "skewed" else 301)
        newer = {"org_id": "org-2", "billing_url": "https://portal.test/b2"}
        self._after_first_read(monkeypatch, lambda: guard.record_nous_rate_limit(
            default_cooldown=900.0, free_plan=newer))
        cooldown = guard.active_nous_cooldown()
        assert cooldown == guard.NousCooldown(wall.now + 900, "org-2", "https://portal.test/b2")
        with open(guard._state_path(), encoding="utf-8-sig") as f:
            assert json.load(f)["reset_at"] == wall.now + 900

    @staticmethod
    @contextlib.contextmanager
    def _held_lock(anonymous=False):
        """Another live holder of the state gate (paused mid-correction): this process, under another name."""
        from agent import nous_rate_guard as guard

        with guard._state_lock(guard._state_path(anonymous=anonymous), timeout=1) as got:
            assert got is guard._Lock.HELD
            yield

    @staticmethod
    def _paused_after_relock(monkeypatch, other_session):
        """Pause the reader right after its re-read under the lock and run *other_session* to completion meanwhile."""
        from agent import nous_rate_guard as guard

        real_load, calls = guard._load_state, []

        def load(path):
            state = real_load(path)
            calls.append(state)
            if len(calls) == 2:  # the re-read, under the lock
                worker = threading.Thread(target=other_session)
                worker.start()
                worker.join(10)
                assert not worker.is_alive()
            return state

        monkeypatch.setattr(guard, "_load_state", load)
        return calls

    @pytest.mark.parametrize("phase", ["skewed", "expired"])
    def test_a_429_while_a_paused_reader_holds_the_lock_is_not_written_under_it(self, wall, monkeypatch, caplog, phase):
        """Writing after the lock wait would be overwritten (re-anchor) or deleted (expiry) by the resuming reader
        while the writer reported it recorded. The writer gives up instead; the next 429 records it again."""
        from agent import nous_rate_guard as guard

        wall.now = self.REAL + (86400 if phase == "skewed" else 0)
        guard.record_nous_rate_limit()
        wall.now = self.REAL + (0 if phase == "skewed" else 301)
        monkeypatch.setattr(guard, "_STATE_LOCK_TIMEOUT_S", 0.05)
        calls = self._paused_after_relock(monkeypatch, lambda: guard.record_nous_rate_limit(
            default_cooldown=900.0, free_plan={"org_id": "org-2"}))
        caplog.set_level(logging.INFO, logger=guard.__name__)
        caplog.clear()  # Exclude the successful setup write even when INFO was already enabled.
        cooldown = guard.active_nous_cooldown()
        assert len(calls) == 2
        assert "Nous rate limit recorded" not in caplog.text
        assert "Nous rate limit not recorded" in caplog.text
        if phase == "skewed":
            assert cooldown == guard.NousCooldown(self.REAL + 300, None, None)
            with open(guard._state_path(), encoding="utf-8-sig") as f:
                assert json.load(f)["reset_at"] == self.REAL + 300
        else:
            assert cooldown is None and not os.path.exists(guard._state_path())

    def test_a_clear_while_a_paused_reader_holds_the_lock_reports_it_was_not_cleared(self, wall, monkeypatch, caplog):
        from agent import nous_rate_guard as guard

        wall.now = self.REAL + 86400
        guard.record_nous_rate_limit()
        wall.now = self.REAL
        monkeypatch.setattr(guard, "_STATE_LOCK_TIMEOUT_S", 0.05)
        self._paused_after_relock(monkeypatch, guard.clear_nous_rate_limit)
        caplog.set_level(logging.INFO, logger=guard.__name__)
        assert guard.active_nous_cooldown() == guard.NousCooldown(self.REAL + 300, None, None)
        assert "Nous rate limit not cleared" in caplog.text

    @pytest.mark.parametrize("op", ["record", "clear"])
    def test_a_writer_that_cannot_get_the_lock_changes_nothing(self, wall, monkeypatch, op):
        from agent import nous_rate_guard as guard

        guard.record_nous_rate_limit()
        with open(guard._state_path(), encoding="utf-8-sig") as f:
            before = f.read()
        monkeypatch.setattr(guard, "_STATE_LOCK_TIMEOUT_S", 0.05)
        with self._held_lock():
            if op == "record":
                guard.record_nous_rate_limit(default_cooldown=900.0)
            else:
                guard.clear_nous_rate_limit()
        with open(guard._state_path(), encoding="utf-8-sig") as f:
            assert f.read() == before

    @pytest.mark.parametrize("phase", ["skewed", "expired"])
    def test_a_reader_never_waits_for_the_lock(self, wall, monkeypatch, phase):
        """It runs on event loops (auxiliary client resolution): a busy lock answers at once from the file as it
        stands, without correcting it. A skewed wait keeps its stored, longer deadline (as main reads it)."""
        from agent import nous_rate_guard as guard

        wall.now = self.REAL + (86400 if phase == "skewed" else 0)
        guard.record_nous_rate_limit()
        wall.now = self.REAL + (0 if phase == "skewed" else 301)
        with open(guard._state_path(), encoding="utf-8-sig") as f:
            before = f.read()
        monkeypatch.setattr(guard, "_STATE_LOCK_TIMEOUT_S", 60.0)
        answers = []
        with self._held_lock():
            reader = threading.Thread(target=lambda: answers.append(guard.active_nous_cooldown()))
            reader.start()
            reader.join(5)
            waited = reader.is_alive()
        reader.join()
        expected = guard.NousCooldown(self.REAL + 86400 + 300) if phase == "skewed" else None
        assert not waited and answers == [expected]
        with open(guard._state_path(), encoding="utf-8-sig") as f:
            assert f.read() == before

    def test_a_busy_reader_sees_a_429_the_holder_published_after_its_first_read(self, wall, monkeypatch):
        """The first read found an expired wait; meanwhile the lock holder saved a new 429. The busy reader must
        not answer from its stale first read and let a request through."""
        from agent import nous_rate_guard as guard

        guard.record_nous_rate_limit()
        wall.now = self.REAL + 301
        real_load, calls = guard._load_state, []

        def load(path):
            calls.append(path)
            state = real_load(path)
            if len(calls) == 1:  # the holder publishes the newer 429 right after this read
                guard._save_window({}, now=wall.now, reset_at=wall.now + 900, anonymous=False)
            return state

        monkeypatch.setattr(guard, "_load_state", load)
        with self._held_lock():
            assert guard.active_nous_cooldown() == guard.NousCooldown(self.REAL + 301 + 900)
        with open(guard._state_path(), encoding="utf-8-sig") as f:
            assert json.load(f)["reset_at"] == self.REAL + 301 + 900

    # ---- one gate for every change, whatever happens to the old sibling .lock ----

    @staticmethod
    def _spoil_lock_file(kind, monkeypatch, tmp_path):
        """The old flock file becomes unusable: unreadable (another user's), flock unsupported (ENOLCK), or a symlink
        to an unrelated file (whose bytes and mode must stay as they are)."""
        import errno
        import fcntl
        from agent import nous_rate_guard as guard

        lock = f"{guard._state_path()}.lock"
        os.makedirs(os.path.dirname(lock), exist_ok=True)
        if kind == "enolck":
            def flock(*_args):
                raise OSError(errno.ENOLCK, "No locks available")
            monkeypatch.setattr(fcntl, "flock", flock)
            return None
        if kind == "unreadable":
            if os.geteuid() == 0:
                pytest.skip("root opens any file")
            open(lock, "a").close()
            os.chmod(lock, 0o000)
            return None
        unrelated = tmp_path / "unrelated-secret"
        unrelated.write_text("secret")
        unrelated.chmod(0o600)
        with contextlib.suppress(FileNotFoundError):
            os.unlink(lock)
        os.symlink(unrelated, lock)
        return unrelated

    @staticmethod
    def _holder(pid, *, ns=None, start="x"):
        from process_identity import pid_namespace_id

        return f"holder_pid{pid}_ns{ns or pid_namespace_id() or 'x'}_st{start}_{'0' * 16}"

    @staticmethod
    def _plant_gate(*names):
        from agent import nous_rate_guard as guard

        gate = f"{guard._state_path()}.gate"
        os.makedirs(gate)
        for name in names:
            open(os.path.join(gate, name), "x").close()
        return gate

    @staticmethod
    def _dead_pid():
        import subprocess
        import sys

        child = subprocess.Popen([sys.executable, "-c", "pass"])
        child.wait()
        return child.pid

    @pytest.mark.platforms("posix")
    @pytest.mark.parametrize("kind", ["unreadable", "enolck", "symlink"])
    def test_an_unusable_lock_file_does_not_matter(self, wall, monkeypatch, tmp_path, caplog, kind):
        import stat
        from agent import nous_rate_guard as guard

        unrelated = self._spoil_lock_file(kind, monkeypatch, tmp_path)
        caplog.set_level(logging.DEBUG, logger=guard.__name__)
        wall.now = self.REAL + 86400
        guard.record_nous_rate_limit()
        wall.now = self.REAL
        assert guard.active_nous_cooldown() == guard.NousCooldown(self.REAL + 300)  # corrected, under the gate
        with open(guard._state_path(), encoding="utf-8-sig") as f:
            assert json.load(f)["reset_at"] == self.REAL + 300
        guard.clear_nous_rate_limit()
        assert not os.path.exists(guard._state_path())
        guard.record_nous_rate_limit(free_plan={"org_id": "org-1"})
        guard.clear_upgraded_free_plan_limit("org-1")
        assert not os.path.exists(guard._state_path())
        assert "locked by another process" not in caplog.text
        assert sorted(os.listdir(os.path.dirname(guard._state_path()))) == (["nous.json.lock"] if kind != "enolck" else [])
        if unrelated is not None:
            assert unrelated.read_text() == "secret" and stat.S_IMODE(unrelated.stat().st_mode) == 0o600

    @pytest.mark.platforms("posix")
    @pytest.mark.parametrize("kind", ["unreadable", "enolck"])
    def test_a_live_holder_keeps_the_gate_when_the_lock_file_turns_unusable(self, wall, monkeypatch, tmp_path,
                                                                           caplog, kind):
        """Nothing gets past a live holder: a sibling file it no longer matters for cannot open a second way in."""
        from agent import nous_rate_guard as guard

        wall.now = self.REAL + 86400
        guard.record_nous_rate_limit()
        wall.now = self.REAL
        with open(guard._state_path(), encoding="utf-8-sig") as f:
            before = f.read()
        monkeypatch.setattr(guard, "_STATE_LOCK_TIMEOUT_S", 0.05)
        caplog.set_level(logging.WARNING, logger=guard.__name__)
        with self._held_lock():
            self._spoil_lock_file(kind, monkeypatch, tmp_path)
            guard.record_nous_rate_limit(default_cooldown=900.0)
            guard.clear_nous_rate_limit()
            assert guard.active_nous_cooldown() == guard.NousCooldown(self.REAL + 86400 + 300)
            with open(guard._state_path(), encoding="utf-8-sig") as f:
                assert f.read() == before
        assert "Nous rate limit not recorded: its state file is locked by another process" in caplog.text
        assert "Nous rate limit not cleared: its state file is locked by another process" in caplog.text

    @pytest.mark.platforms("linux")
    def test_clock_step_cannot_steal_a_live_gate(self, wall, monkeypatch):
        import psutil
        from agent import nous_rate_guard as guard

        path = guard._state_path()
        with guard._state_lock(path, timeout=0) as first:
            assert first is guard._Lock.HELD
            shifted = psutil.boot_time() + 3600
            monkeypatch.setattr(psutil._pslinux, "boot_time", lambda: shifted)
            with guard._state_lock(path, timeout=0) as second:
                assert second is guard._Lock.BUSY

    @pytest.mark.platforms("posix")
    @pytest.mark.parametrize("who", ["exited", "reused-pid", "earlier-run-of-this-pid"])
    def test_a_dead_holders_gate_is_taken_over(self, wall, caplog, who):
        from agent import nous_rate_guard as guard

        if who == "exited":
            name = self._holder(self._dead_pid())
        elif who == "reused-pid":  # a live process now has that pid, started at another time
            name = self._holder(os.getppid(), start="1")
        else:  # a restarted container's process 1, say: same pid, earlier start
            name = self._holder(os.getpid(), start="1")
        gate = self._plant_gate(name)
        caplog.set_level(logging.INFO, logger=guard.__name__)
        guard.record_nous_rate_limit()
        assert guard.active_nous_cooldown() == guard.NousCooldown(self.REAL + 300)
        assert "taken over from a process that is gone" in caplog.text
        assert not os.path.exists(gate)

    def test_a_reader_takes_over_a_dead_holder_without_waiting(self, wall):
        from agent import nous_rate_guard as guard

        guard.record_nous_rate_limit()
        wall.now = self.REAL + 301
        gate = self._plant_gate(self._holder(self._dead_pid()))
        assert guard.active_nous_cooldown() is None
        assert not os.path.exists(guard._state_path()) and not os.path.exists(gate)

    @pytest.mark.parametrize("entries", [pytest.param("foreign-namespace", marks=pytest.mark.platforms("linux")),
                                         "unknown-start", "not-a-holder", "two-holders"])
    def test_a_holder_not_proven_dead_keeps_the_gate(self, wall, monkeypatch, caplog, entries):
        from agent import nous_rate_guard as guard

        names = {"foreign-namespace": [self._holder(self._dead_pid(), ns="1")],
                 "unknown-start": [self._holder(os.getppid())],
                 "not-a-holder": ["something-else"],
                 "two-holders": [self._holder(self._dead_pid()), self._holder(self._dead_pid(), start="2")]}[entries]
        gate = self._plant_gate(*names)
        monkeypatch.setattr(guard, "_STATE_LOCK_TIMEOUT_S", 0.05)
        caplog.set_level(logging.WARNING, logger=guard.__name__)
        guard.record_nous_rate_limit()
        assert not os.path.exists(guard._state_path())
        assert sorted(os.listdir(gate)) == sorted(names)
        assert "Nous rate limit not recorded: its state file is locked by another process" in caplog.text

    @pytest.mark.platforms("posix")
    def test_a_dead_holder_this_user_cannot_take_over_is_reported(self, wall, monkeypatch, caplog):
        """A gate left by root (here: a directory this user may not write), whose holder is gone."""
        from agent import nous_rate_guard as guard

        if os.geteuid() == 0:
            pytest.skip("root writes anywhere")
        name = self._holder(self._dead_pid())
        gate = self._plant_gate(name)
        os.chmod(gate, 0o500)
        try:
            monkeypatch.setattr(guard, "_STATE_LOCK_TIMEOUT_S", 0.05)
            caplog.set_level(logging.WARNING, logger=guard.__name__)
            guard.record_nous_rate_limit()
            assert not os.path.exists(guard._state_path()) and os.listdir(gate) == [name]
            assert "cannot take it over; remove it" in caplog.text
        finally:
            os.chmod(gate, 0o700)

    @pytest.mark.platforms("posix")
    def test_a_symlinked_gate_is_never_followed(self, wall, monkeypatch, tmp_path, caplog):
        from agent import nous_rate_guard as guard

        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        name = self._holder(self._dead_pid())
        (elsewhere / name).touch()
        os.makedirs(os.path.dirname(guard._state_path()), exist_ok=True)
        os.symlink(elsewhere, f"{guard._state_path()}.gate")
        monkeypatch.setattr(guard, "_STATE_LOCK_TIMEOUT_S", 0.05)
        caplog.set_level(logging.WARNING, logger=guard.__name__)
        guard.record_nous_rate_limit()
        assert not os.path.exists(guard._state_path())
        assert os.listdir(elsewhere) == [name]
        assert "is not a directory; remove it" in caplog.text

    def test_one_of_two_takers_of_a_dead_holder_wins(self, wall, monkeypatch):
        """Both judged the same holder dead; the second's rename of that exact name finds it gone and leaves the
        first one's gate alone."""
        from agent import nous_rate_guard as guard

        gate = self._plant_gate(self._holder(self._dead_pid()))
        first, real_dead, results = guard._holder_name(), guard._holder_is_dead, []

        def judged_then_overtaken(name):
            dead = real_dead(name)
            if not results:  # the first taker runs to completion between the second's judgement and its rename
                results.append(None)
                results[0] = guard._try_gate(gate, first)
            return dead

        monkeypatch.setattr(guard, "_holder_is_dead", judged_then_overtaken)
        second = guard._holder_name()
        assert guard._try_gate(gate, second) is guard._Lock.BUSY
        assert results == [guard._Lock.HELD] and os.listdir(gate) == [first]

    def test_an_empty_gate_directory_is_no_holder(self, wall):
        from agent import nous_rate_guard as guard

        gate = self._plant_gate()
        guard.record_nous_rate_limit()
        assert guard.active_nous_cooldown() == guard.NousCooldown(self.REAL + 300)
        assert not os.path.exists(gate)

    @pytest.mark.platforms("posix")
    def test_no_gate_means_no_write(self, wall, monkeypatch, caplog):
        from agent import nous_rate_guard as guard

        if os.geteuid() == 0:
            pytest.skip("root writes anywhere")
        guard.record_nous_rate_limit()
        wall.now = self.REAL + 301
        directory = os.path.dirname(guard._state_path())
        with open(guard._state_path(), encoding="utf-8-sig") as f:
            before = f.read()
        caplog.set_level(logging.WARNING, logger=guard.__name__)
        os.chmod(directory, 0o500)
        try:
            guard.record_nous_rate_limit(default_cooldown=900.0)
            assert guard.active_nous_cooldown() is None
            with open(guard._state_path(), encoding="utf-8-sig") as f:
                assert f.read() == before
        finally:
            os.chmod(directory, 0o700)
        assert "Nous rate limit not recorded: its state directory is not writable" in caplog.text

    def test_a_gate_that_cannot_be_made_blocks_every_write(self, wall, monkeypatch):
        """Even where the state file itself could still be written: no change goes around the gate."""
        import errno
        from agent import nous_rate_guard as guard

        wall.now = self.REAL + 86400
        guard.record_nous_rate_limit()
        wall.now = self.REAL
        with open(guard._state_path(), encoding="utf-8-sig") as f:
            before = f.read()
        real_mkdir = os.mkdir

        def mkdir(path, *args, **kwargs):
            if ".gate" in os.fspath(path):
                raise OSError(errno.ENOSPC, "No space left on device")
            return real_mkdir(path, *args, **kwargs)

        monkeypatch.setattr(os, "mkdir", mkdir)
        guard.record_nous_rate_limit(default_cooldown=900.0)
        assert guard.active_nous_cooldown() == guard.NousCooldown(self.REAL + 86400 + 300)  # answered, not corrected
        guard.clear_nous_rate_limit()
        with open(guard._state_path(), encoding="utf-8-sig") as f:
            assert f.read() == before

    def test_the_gate_changes_no_permission(self, wall, monkeypatch):
        """Only the state file's own atomic write may set a mode (on its temp file); the gate never does."""
        from agent import nous_rate_guard as guard

        calls, in_gate = [], []
        for attr in ("chmod", "fchmod", "lchmod"):
            if hasattr(os, attr):
                real = getattr(os, attr)
                monkeypatch.setattr(os, attr, lambda target, *a, _real=real, _attr=attr, **k: (
                    calls.append((_attr, target, bool(in_gate))), _real(target, *a, **k))[1])
        for helper in ("_try_gate", "_remove_gate_dir"):
            def traced(*args, _real=getattr(guard, helper)):
                in_gate.append(True)
                try:
                    return _real(*args)
                finally:
                    in_gate.pop()
            monkeypatch.setattr(guard, helper, traced)
        self._plant_gate(self._holder(self._dead_pid()))
        wall.now = self.REAL + 86400
        guard.record_nous_rate_limit()
        wall.now = self.REAL
        assert guard.active_nous_cooldown() == guard.NousCooldown(self.REAL + 300)
        guard.clear_nous_rate_limit()
        assert os.listdir(os.path.dirname(guard._state_path())) == []
        assert not [c for c in calls if c[2] or ".gate" in str(c[1]) or str(c[1]).endswith(".lock")]

    def test_the_gate_serializes_processes(self, rate_guard_env, tmp_path):
        """Read-modify-write under the gate from four processes at once loses no update."""
        import subprocess
        import sys

        counter = tmp_path / "counter"
        counter.write_text("0")
        script = (
            "import sys\n"
            "from agent import nous_rate_guard as g\n"
            "for _ in range(25):\n"
            "    with g._state_lock(g._state_path(), timeout=60) as got:\n"
            "        assert got is g._Lock.HELD, got\n"
            "        n = int(open(sys.argv[1]).read())\n"
            "        open(sys.argv[1], 'w').write(str(n + 1))\n")
        env = {**os.environ, "PYTHONPATH": os.getcwd() + os.pathsep + os.environ.get("PYTHONPATH", "")}
        workers = [subprocess.Popen([sys.executable, "-c", script, str(counter)], env=env) for _ in range(4)]
        assert [w.wait(120) for w in workers] == [0, 0, 0, 0]
        assert counter.read_text() == "100"

    def test_a_moved_cooldown_can_be_cleared(self, wall):
        from agent import nous_rate_guard as guard

        wall.now = self.REAL + 86400
        guard.record_nous_rate_limit()
        wall.now = self.REAL
        assert guard.nous_rate_limit_remaining() == 300
        guard.clear_nous_rate_limit()
        assert guard.nous_rate_limit_remaining() is None

"""Run the job queue: start queued jobs where they fit and follow them to the end.

    uv run reason8 jobs dispatch            # in the foreground; as a service on Fractal

One thread per host, so a host that does not answer holds up no other. Each pass of a host
(every few seconds) asks the host's helper what has become of the host's jobs, and then:

- adopts jobs that still run (after a dispatcher restart nothing else is needed);
- stops the jobs of a paused host, and cancelled jobs, and puts them back in the queue (or
  in ``failed/`` when cancelled) once none of their processes is left;
- moves jobs that ended to ``done/`` (after copying their results) or back to the queue, and
  to ``failed/`` after their last attempt, or when a declared result is not there;
- stops every job of a host whose disk is under its stop floor, and puts them back in the
  queue;
- starts queued jobs that fit (`reason8.jobs.placement`), unless the host is paused or a
  disk of it is under its floor (or could not be checked): the highest priority first,
  oldest first within a priority. A job above ``filler`` that does not fit, after a minute
  in the queue, has running filler jobs stopped and queued again when that makes room for
  it, as few as needed; jobs of other priorities are never stopped.

A resumed host that does not answer while queued jobs could run there is sent a Wake-on-LAN
packet, when its settings say how (`reason8.jobs.wol`), at most once per cooldown. A host
with ``keep_awake`` is held awake while it has work and for a grace period after a job ends
there, so the next job of a series does not find it asleep; a pause ends the hold at once.

A host that does not answer keeps its jobs as they were: they may still run, or be frozen in
a sleeping laptop. When it answers again, the pass above runs first, so a pause asked for
while it was away is carried out before anything new starts. A job is never in the queue
while a process of it is alive, so it never runs twice at once.

A second thread per host brings finished jobs' declared outputs back to Fractal
(`reason8.jobs.collection`), one job at a time, while the host is resumed and answers; it
looks for them as often as the host's passes run.

Stopping the dispatcher leaves the jobs running; the next dispatcher adopts them. A copy of
outputs stops with it and continues where it was when the next dispatcher starts.
"""

from __future__ import annotations

import argparse
import os
import signal
import threading
import time
from enum import Enum, auto
from pathlib import Path

from reason8.jobs import placement, stage, transport, wol
from reason8.jobs.collection import Collector
from reason8.jobs.hosts import Host, load_hosts
from reason8.jobs.queue import HostPause, Job, JobQueue, default_root, start_order
from reason8.jobs.transport import HelperError, Unreachable

KEEP_AWAKE_SCRIPT = Path(__file__).with_name("keep-awake.ps1")
# a paused host with nothing of ours on it is only probed now and then, for `jobs status`
IDLE_PROBE_SECONDS = 60
UNREACHABLE_RETRY_SECONDS = 30
# a job waits this long before running filler jobs are stopped for it, so that a host with
# room has a pass to take it first
PREEMPT_AFTER_SECONDS = 60


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_root_argument(parser)
    parser.add_argument(
        "--interval", type=float, default=5.0, help="seconds between passes of a host"
    )
    parser.add_argument("--once", action="store_true", help="one pass of every host, then exit")


def add_root_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="the queue's folder, holding hosts.toml (default: <data>/jobs)",
    )


def run(args: argparse.Namespace) -> int:
    queue = JobQueue(args.root or default_root())
    hosts = load_hosts(queue.root / "hosts.toml")
    with queue.dispatcher_lock():
        Dispatcher(queue, hosts, args.interval).run(once=args.once)
    return 0


class Dispatcher:
    def __init__(self, queue: JobQueue, hosts: dict[str, Host], interval: float) -> None:
        self.queue = queue
        self.stopping = threading.Event()
        self.workers = [HostWorker(queue, host, stopping=self.stopping) for host in hosts.values()]
        self.interval = interval
        self.collectors = [
            Collector(queue, host, hosts, should_stop=self.stopping.is_set)
            for host in hosts.values()
        ]

    def run(self, once: bool = False) -> None:
        self.queue.log("dispatcher started", pid=os.getpid())
        if once:
            for worker in self.workers:
                worker.tick()
            for collector in self.collectors:
                collector.automatic_pass()
            return
        for signal_number in (signal.SIGTERM, signal.SIGINT):
            signal.signal(signal_number, lambda *_: self.stopping.set())
        threads = [
            threading.Thread(target=self.loop, args=(worker,), name=worker.host.name, daemon=True)
            for worker in self.workers
        ]
        threads += [
            threading.Thread(
                target=self.collect_loop,
                args=(collector,),
                name=f"{collector.host.name}-collect",
                daemon=True,
            )
            for collector in self.collectors
        ]
        for thread in threads:
            thread.start()
        while not self.stopping.wait(1):
            pass
        for thread in threads:
            thread.join(timeout=120)
        self.queue.log("dispatcher stopped", pid=os.getpid())

    def loop(self, worker: HostWorker) -> None:
        while not self.stopping.is_set():
            try:
                reachable = worker.tick()
            except Exception as error:  # keep the other passes going; the log shows it
                self.queue.log("error", host=worker.host.name, error=repr(error))
                reachable = False
            self.stopping.wait(self.interval if reachable else UNREACHABLE_RETRY_SECONDS)

    def collect_loop(self, collector: Collector) -> None:
        while not self.stopping.is_set():
            try:
                collector.automatic_pass()
            except Exception as error:  # keep the other passes going; the log shows it
                self.queue.log("error", host=collector.host.name, error=repr(error))
            self.stopping.wait(self.interval)


class LaunchOutcome(Enum):
    SKIPPED = auto()
    UNANSWERED = auto()


class HostWorker:
    """One host's pass. `reason8 jobs pause` and `cancel` run the same pass at once, so they
    stop jobs within seconds whether or not the dispatcher runs."""

    def __init__(
        self, queue: JobQueue, host: Host, *, stopping: threading.Event | None = None
    ) -> None:
        self.queue = queue
        self.host = host
        self.stopping = stopping
        self.last_probe = 0.0
        self.last_wake: float | None = None
        # attempts this worker started or adopted
        self.followed: set[str] = set()
        self.logged_damage: str | None = None
        self._pass_probe: dict | None = None
        self._pass_running: list[Job] | None = None

    def stop_requested(self, job: Job | None = None) -> bool:
        if self.is_paused() or (self.stopping is not None and self.stopping.is_set()):
            return True
        return job is not None and (job.cancel_requested or self.queue.is_cancel_requested(job.id))

    def tick(self, force_probe: bool = False, collect: bool = True) -> bool:
        """One pass; ``False`` when the host did not answer."""
        if self.is_paused() and not force_probe and not self.running_jobs():
            if time.time() - self.last_probe < IDLE_PROBE_SECONDS:
                return True
        with self.queue.lock(self.host.name):
            # read under the lock: `jobs pause` may have stopped the jobs while this waited
            pause = self.host_pause()
            paused = pause.paused
            self.log_damage(pause)
            running = self.running_jobs()
            try:
                probe = transport.call_helper(self.host, self.probe_request(running, paused))
            except (Unreachable, HelperError) as error:
                self.record_status(paused, error=error)
                if isinstance(error, Unreachable) and not paused:
                    self.wake_for_queued_jobs()
                return False
            self.last_probe = time.time()
            hold = placement.disk_hold(self.host, probe)
            self.record_status(paused, probe=probe, hold=hold)
            stop_reason = "host paused" if paused else placement.disk_stop(self.host, probe)
            if stop_reason:
                stage.stop_stage(self.queue, self.host.name)
            for job in running:
                self.reconcile(job, probe["attempts"][job.token], stop_reason)
            if not (paused or hold):
                self.start_jobs(probe)
        if collect:
            self.collect_results()
        return True

    def is_paused(self) -> bool:
        return self.host_pause().paused

    def host_pause(self) -> HostPause:
        return self.queue.host_pauses([self.host])[self.host.name]

    def log_damage(self, pause: HostPause) -> None:
        """Say once why the host counts as paused though nobody may have paused it."""
        if pause.damage and pause.damage != self.logged_damage:
            self.queue.log("pause record damaged", host=self.host.name, error=pause.damage)
        self.logged_damage = pause.damage

    def wake_for_queued_jobs(self) -> None:
        if not wol.can_wake(self.host):
            return
        waiting = len(self.jobs_worth_waking_for())
        if not waiting:
            return
        now = time.monotonic()
        if self.last_wake is not None and now - self.last_wake < self.host.wol_cooldown_seconds:
            return
        self.last_wake = now
        try:
            wol.wake(self.host)
        except wol.WakeError as error:
            self.queue.log("wake failed", host=self.host.name, error=str(error))
            return
        self.queue.log("wake sent", host=self.host.name, queued=waiting)

    def jobs_worth_waking_for(self) -> list[Job]:
        return [job for job in self.eligible_jobs() if placement.could_ever_run(job, self.host)]

    def running_jobs(self) -> list[Job]:
        return [job for job in self.queue.jobs("running") if job.host == self.host.name]

    def probe_request(self, running: list[Job], paused: bool) -> dict:
        eligible = self.eligible_jobs()
        stage_verified = []
        if self.host.data_path is not None:
            seen_stages: set[tuple[str, str]] = set()
            for job in eligible:
                for decl in job.stage:
                    digest = decl.get("digest")
                    if digest is None:
                        continue
                    key = (decl["target"], digest)
                    if key not in seen_stages:
                        seen_stages.add(key)
                        stage_verified.append(
                            {
                                "root": self.host.data_path,
                                "target": decl["target"],
                                "digest": digest,
                            }
                        )
        request = {
            "action": "probe",
            "attempts": [{"token": job.token, "prefix": self.prefix(job)} for job in running],
            "code_directories": sorted(
                {self.code_directory(job.commit) for job in eligible if job.commit}
            ),
            "stage_verified": stage_verified,
            "nvidia_smi": self.host.nvidia_smi if self.host.gpu else None,
            "disk_paths": self.host.disk_paths,
        }
        if self.host.keep_awake:
            wanted = not paused and bool(
                running or self.jobs_worth_waking_for() or self.in_grace_period()
            )
            request["keep_awake"] = self.keep_awake_settings(wanted)
        return request

    def reconcile(self, job: Job, state: dict, stop_reason: str | None) -> None:
        """Follow one running attempt; ``stop_reason`` stops it and puts it back in the queue."""
        if job.directory is None:
            job.directory = state["directory"]
            self.queue.write("running", job)
        if state["state"] == "running":
            cancelled = job.cancel_requested or self.queue.is_cancel_requested(job.id)
            if not (stop_reason or cancelled):
                self.adopt(job, state)
                return
            if self.stop(job):
                if cancelled:
                    job.cancel_requested = True
                    self.finish(job, "failed", "cancelled")
                else:
                    self.requeue(job, "stopped", stop_reason)
            return
        if state["leftover"] and not self.stop(job):
            return  # processes of it are still alive; try again on the next pass
        if state["state"] == "unlaunched":
            stage.stop_stage(self.queue, self.host.name)
            if job.cancel_requested or self.queue.is_cancel_requested(job.id):
                job.cancel_requested = True
                self.finish(job, "failed", "cancelled")
            else:
                self.requeue(job, "not launched", "the launch did not reach the host")
            return
        if state["state"] == "exited" and state["exit_code"] == 0:
            if job.exit_code == 0:
                return  # its results are being copied
            job.exit_code = 0
            if job.results:
                self.queue.write("running", job)
                return
            self.finish(job, "done", None)
            return
        if state["state"] == "exited":
            self.fail(job, f"exit code {state['exit_code']}", state["exit_code"])
            return
        self.fail(job, "its processes are gone without an exit record", None)

    def adopt(self, job: Job, state: dict) -> None:
        """Take on a job this worker did not start, for example after a dispatcher restart."""
        if job.token in self.followed:
            return
        self.followed.add(job.token)
        if job.pid != state["pid"]:
            job.pid = state["pid"]
            self.queue.write("running", job)
        self.queue.log("adopted", job=job.id, host=self.host.name, pid=job.pid)

    def stop(self, job: Job) -> bool:
        """Stop every process of the job's attempt; ``True`` when none is left."""
        try:
            result = transport.call_helper(
                self.host,
                {
                    "action": "stop",
                    "tokens": [job.token],
                    "grace_seconds": self.host.stop_grace_seconds,
                },
            )
        except (Unreachable, HelperError) as error:
            self.queue.log("stop failed", job=job.id, host=self.host.name, error=str(error))
            return False
        remaining = result["remaining"][job.token]
        if remaining:
            self.queue.log("stop incomplete", job=job.id, host=self.host.name, left=remaining)
        return remaining == 0

    def fail(self, job: Job, reason: str, exit_code: int | None) -> None:
        job.failures += 1
        job.history.append(
            {
                "attempt": job.attempt,
                "host": self.host.name,
                "launched": job.launched,
                "ended": round(time.time(), 3),
                "reason": reason,
                "exit_code": exit_code,
                "log": self.log_tail(job),
            }
        )
        job.exit_code = exit_code
        if job.cancel_requested or self.queue.is_cancel_requested(job.id):
            job.cancel_requested = True
            self.finish(job, "failed", "cancelled")
        elif job.failures >= job.max_attempts:
            self.finish(job, "failed", f"{reason}, {job.failures} of {job.max_attempts} failures")
        else:
            self.note_job_end()
            self.requeue(job, "retry", reason)

    def requeue(self, job: Job, event: str, reason: str) -> None:
        host = job.host
        if not job.history or job.history[-1]["attempt"] != job.attempt:
            job.history.append(
                {
                    "attempt": job.attempt,
                    "host": host,
                    "launched": job.launched,
                    "ended": round(time.time(), 3),
                    "reason": reason,
                }
            )
        job.host = None
        job.pid = None
        job.exit_code = None
        job.reason = reason
        self.queue.move(job, "running", "queued", event, from_host=host, reason=reason)

    def finish(self, job: Job, state: str, reason: str | None) -> None:
        job.finished = round(time.time(), 3)
        job.reason = reason
        self.queue.clear_cancel(job.id)
        self.note_job_end()
        self.queue.move(job, "running", state, state, reason=reason)

    def note_job_end(self) -> None:
        """Start the keep-awake grace period. Kept with the host's status, so a restarted
        dispatcher holds the host for the rest of it."""
        status = self.queue.host_status(self.host.name) or {"host": self.host.name}
        status["job_ended"] = round(time.time(), 3)
        self.queue.write_host_status(self.host.name, status)

    def in_grace_period(self) -> bool:
        ended = (self.queue.host_status(self.host.name) or {}).get("job_ended")
        return ended is not None and time.time() - ended < self.host.keep_awake_grace_seconds

    def start_jobs(self, probe: dict) -> None:
        """Start what fits, highest priority first. A job above ``filler`` that has waited a
        while and fits once some running filler jobs stop has them stopped and queued again.

        A pause ends the pass: `jobs pause` waits for the host's lock, and shipping code can
        take minutes."""
        running = self.running_jobs()
        present = set(probe["code_present"])
        self._pass_probe = probe
        self._pass_running = running
        try:
            for job in self.eligible_jobs():
                if self.is_paused():
                    return
                current_probe = self._pass_probe
                try:
                    if stage.precheck_disk(self.host, job, current_probe) is not None:
                        continue
                except stage.StageSourceMissing as error:
                    self.reject(job, str(error))
                    continue
                if placement.refusal(job, self.host, current_probe, running) is not None:
                    if time.time() - queued_since(job) < PREEMPT_AFTER_SECONDS:
                        continue
                    to_stop = placement.filler_to_stop(job, self.host, current_probe, running)
                    if to_stop is None:
                        continue
                    if not self.make_room(job, to_stop):
                        return
                    current_probe, running = placement.without(current_probe, running, to_stop)
                    self._pass_probe = current_probe
                    self._pass_running = running
                if job.commit and self.code_directory(job.commit) not in present:
                    try:
                        transport.ship_code(self.host, job.commit, self.code_directory(job.commit))
                    except (Unreachable, HelperError) as error:
                        self.queue.log("code not shipped", host=self.host.name, error=str(error))
                        return
                    except transport.CommitUnavailable as error:
                        self.reject(job, str(error))
                        continue
                    present.add(self.code_directory(job.commit))
                    if self.is_paused():
                        return
                result = self.launch(job)
                if result is LaunchOutcome.UNANSWERED:
                    return  # the host stopped answering; the next pass sorts it out
                if result is LaunchOutcome.SKIPPED:
                    continue
                running.append(result)
        finally:
            self._pass_probe = None
            self._pass_running = None

    def reject(self, queued: Job, reason: str) -> None:
        """Fail a job that could not start on any host, without an attempt."""
        job = self.queue.claim(queued.id)
        if job is None:
            return
        job.host = self.host.name
        self.finish(job, "failed", reason)

    def make_room(self, job: Job, to_stop: list[Job]) -> bool:
        """Stop the filler jobs and queue them again; ``False`` when one is not stopped yet."""
        for filler in to_stop:
            if not self.stop(filler):
                return False
            self.requeue(filler, "preempted", f"stopped to make room for {job.priority} {job.id}")
        return True

    def eligible_jobs(self) -> list[Job]:
        return start_order(
            job for job in self.queue.jobs("queued") if not job.hosts or self.host.name in job.hosts
        )

    def launch(self, queued: Job) -> Job | LaunchOutcome:
        """Claim and start one job. The claim is written before the launch, so a dispatcher
        that dies in between finds the job on this host and resolves it on its next pass."""
        job = self.queue.claim(queued.id)
        if job is None:
            return LaunchOutcome.SKIPPED
        job.attempt += 1
        job.host = self.host.name
        job.launched = round(time.time(), 3)
        job.pid = None
        job.exit_code = None
        job.reason = None
        self.queue.write("running", job)
        self.queue.log("claimed", job=job.id, host=self.host.name, attempt=job.attempt)
        transferred = False
        if job.stage:
            outcome, transferred = self.stage_inputs(job, self._pass_probe)
            if outcome is not None:
                return outcome
        if self.cancel_if_requested(job):
            return LaunchOutcome.SKIPPED
        if self.stop_requested():
            reason = "host paused" if self.is_paused() else "dispatcher stopping"
            self.requeue(job, "stopped", reason)
            return LaunchOutcome.UNANSWERED
        if transferred and self._pass_probe is not None and self._pass_running is not None:
            fresh = self.recheck_after_staging(job, self._pass_running)
            if fresh is None:
                return LaunchOutcome.UNANSWERED
            self._pass_probe = fresh
            if self.cancel_if_requested(job):
                return LaunchOutcome.SKIPPED
            if self.stop_requested():
                reason = "host paused" if self.is_paused() else "dispatcher stopping"
                self.requeue(job, "stopped", reason)
                return LaunchOutcome.UNANSWERED
        try:
            identity = transport.call_helper(self.host, self.launch_request(job))
        except Unreachable as error:
            self.queue.log("launch unanswered", job=job.id, host=self.host.name, error=str(error))
            return LaunchOutcome.UNANSWERED
        except HelperError as error:
            self.fail(job, f"launch failed: {error}", None)
            return LaunchOutcome.SKIPPED
        job.pid = identity["pid"]
        job.directory = os.path.dirname(identity["prefix"])
        self.queue.write("running", job)
        self.followed.add(job.token)
        self.queue.log("started", job=job.id, host=self.host.name, pid=job.pid)
        return job

    def cancel_if_requested(self, job: Job) -> bool:
        if not (job.cancel_requested or self.queue.is_cancel_requested(job.id)):
            return False
        job.cancel_requested = True
        self.finish(job, "failed", "cancelled")
        return True

    def stage_inputs(self, job: Job, probe: dict | None) -> tuple[LaunchOutcome | None, bool]:
        """Sync declared inputs before launch; returns an outcome only when launch must stop."""
        try:
            transferred = stage.stage_job(
                self.host,
                job,
                queue=self.queue,
                probe=probe,
                should_stop=lambda: self.stop_requested(job),
            )
        except stage.StageSourceMissing as error:
            self.finish(job, "failed", str(error))
            return LaunchOutcome.SKIPPED, False
        except stage.StageDiskLow as error:
            if self.cancel_if_requested(job):
                return LaunchOutcome.SKIPPED, False
            self.queue.log("inputs not staged", job=job.id, host=self.host.name, error=str(error))
            self.requeue(job, "disk low", str(error))
            outcome = (
                LaunchOutcome.UNANSWERED
                if "the stop floor" in str(error)
                else LaunchOutcome.SKIPPED
            )
            return outcome, False
        except stage.StageInterrupted:
            if self.cancel_if_requested(job):
                return LaunchOutcome.SKIPPED, False
            reason = "host paused" if self.is_paused() else "dispatcher stopping"
            self.requeue(job, "stopped", reason)
            return LaunchOutcome.UNANSWERED, False
        except Unreachable as error:
            if self.cancel_if_requested(job):
                return LaunchOutcome.SKIPPED, False
            self.queue.log("inputs not staged", job=job.id, host=self.host.name, error=str(error))
            self.requeue(job, "staging unreachable", str(error))
            return LaunchOutcome.UNANSWERED, False
        except HelperError as error:
            if self.cancel_if_requested(job):
                return LaunchOutcome.SKIPPED, False
            self.fail(job, f"staging failed: {error}", None)
            return LaunchOutcome.SKIPPED, False
        return None, transferred

    def recheck_after_staging(self, job: Job, other_running: list[Job]) -> dict | None:
        """Re-probe the host after a transfer so disk floors and budgets stay enforced."""
        paused = self.is_paused()
        try:
            fresh = transport.call_helper(self.host, self.probe_request(other_running, paused))
        except (Unreachable, HelperError) as error:
            self.record_status(paused, error=error)
            if not self.cancel_if_requested(job):
                self.requeue(job, "staging unreachable", str(error))
            return None
        self.last_probe = time.time()
        hold = placement.disk_hold(self.host, fresh)
        self.record_status(paused, probe=fresh, hold=hold)
        if self.cancel_if_requested(job):
            return None
        stop_reason = "host paused" if paused else placement.disk_stop(self.host, fresh)
        if stop_reason:
            self.requeue(job, "stopped", stop_reason)
            return None
        if hold:
            self.requeue(job, "disk low", hold)
            return None
        refusal = placement.refusal(job, self.host, fresh, other_running)
        if refusal is not None:
            self.requeue(job, "requeued after staging", refusal)
            return None
        return fresh

    def launch_request(self, job: Job) -> dict:
        environment = {
            **self.host.environment,
            "REASON8_JOB_ID": job.id,
            "REASON8_JOB_ATTEMPT": str(job.attempt),
            "REASON8_JOB_DIR": self.work_directory(job),
        }
        if self.host.data_path and "REASON8_DATA_DIR" not in environment:
            environment["REASON8_DATA_DIR"] = self.host.data_path
        path = list(self.host.path)
        working_directory = self.host.repository
        if job.commit:
            working_directory = self.code_directory(job.commit)
            environment["PYTHONPATH"] = working_directory
        return {
            "action": "launch",
            "prefix": self.prefix(job),
            "token": job.token,
            "command": job.command,
            "working_directory": working_directory,
            "environment": environment,
            "path": path,
            "nice": self.host.nice,
        }

    def collect_results(self) -> None:
        for job in self.running_jobs():
            if job.exit_code != 0 or not job.results:
                continue
            state, reason = "done", None
            try:
                for result in job.results:
                    transport.copy_results(
                        self.host,
                        "/" if result.startswith("/") else self.work_directory_absolute(job),
                        result.lstrip("/"),
                        self.queue.root / "results" / job.id,
                    )
            except (Unreachable, HelperError) as error:
                self.queue.log("results not copied", job=job.id, error=str(error))
                missing = self.missing_results(job)
                if not missing:
                    continue
                state, reason = "failed", f"exit code 0, but no result at {', '.join(missing)}"
            with self.queue.lock(self.host.name):
                current = self.queue.read("running", job.id)
                if current is not None and current.exit_code == 0:
                    self.finish(current, state, reason)

    def missing_results(self, job: Job) -> list[str]:
        """The declared results the host does not have; none when it cannot say."""
        missing = []
        for result in job.results:
            path = result
            if not result.startswith("/"):
                path = f"{self.work_directory_absolute(job)}/{result}"
            try:
                inventory = transport.call_helper(
                    self.host, {"action": "inventory", "source": path}
                )
            except Unreachable, HelperError:
                return []
            if inventory["missing"]:
                missing.append(result)
        return missing

    def log_tail(self, job: Job, lines: int = 30) -> str | None:
        try:
            result = transport.call_helper(
                self.host, {"action": "tail", "path": self.prefix(job) + ".log", "lines": lines}
            )
        except Unreachable, HelperError:
            return None
        return result["text"]

    def record_status(
        self,
        paused: bool,
        probe: dict | None = None,
        error: Exception | None = None,
        hold: str | None = None,
    ) -> None:
        """Write the host's state for `jobs status`; ``hold`` says why nothing starts there."""
        previous = self.queue.host_status(self.host.name) or {}
        now = round(time.time(), 3)
        status = {
            "host": self.host.name,
            "paused": paused,
            "checked": now,
            "job_ended": previous.get("job_ended"),
        }
        if probe is not None:
            if previous.get("hold") != hold:
                self.queue.log("held" if hold else "hold lifted", host=self.host.name, reason=hold)
            keep_awake_error = probe.get("keep_awake_error")
            if (
                keep_awake_error
                and (previous.get("probe") or {}).get("keep_awake_error") != keep_awake_error
            ):
                self.queue.log("keep awake failed", host=self.host.name, error=keep_awake_error)
            status |= {
                "hold": hold,
                "reachable": True,
                "last_seen": now,
                "probe": {name: value for name, value in probe.items() if name != "attempts"},
                "attempts": probe["attempts"],
            }
        else:
            status |= {
                "reachable": False,
                "error": str(error),
                "hold": previous.get("hold"),
                "last_seen": previous.get("last_seen"),
                "probe": previous.get("probe"),
                "unreachable_since": (
                    previous.get("unreachable_since", now)
                    if previous.get("reachable") is False
                    else now
                ),
            }
        if previous.get("reachable") != status["reachable"]:
            event = "reachable" if status["reachable"] else "unreachable"
            self.queue.log(event, host=self.host.name, error=status.get("error"))
        self.queue.write_host_status(self.host.name, status)

    def keep_awake_settings(self, wanted: bool) -> dict:
        return {
            "wanted": wanted,
            "directory": f"{self.host.work_directory}/keep-awake",
            "powershell": self.host.powershell,
            "script": KEEP_AWAKE_SCRIPT.read_text(encoding="utf-8"),
        }

    def prefix(self, job: Job) -> str:
        return f"{self.host.work_directory}/jobs/{job.id}/attempt-{job.attempt}"

    def work_directory(self, job: Job) -> str:
        return f"{self.host.work_directory}/jobs/{job.id}/work"

    def work_directory_absolute(self, job: Job) -> str:
        assert job.directory is not None
        return f"{job.directory}/work"

    def code_directory(self, commit: str) -> str:
        return f"{self.host.work_directory}/code/{commit}"


def queued_since(job: Job) -> float:
    """When the job last entered the queue: when it was added, or when its last attempt ended."""
    if job.history:
        return job.history[-1].get("ended") or job.submitted
    return job.submitted

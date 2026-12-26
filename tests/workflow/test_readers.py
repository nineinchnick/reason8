import json

import pytest

from reason8.army import samples as army
from reason8.jobs.queue import Job, JobQueue, default_root
from reason8.policy import samples as policy
from reason8.workflow import plan, readers, run
from tests.workflow.test_candidate import setup_candidate


@pytest.fixture
def queue(monkeypatch, tmp_path):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path))
    return JobQueue(default_root())


def test_no_queue_is_created_for_a_plan(monkeypatch, tmp_path):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path))
    assert readers.conflicts([policy.cache_dir()]) == []
    assert not default_root().exists()


def test_a_wrapper_reads_both_folders_through_a_cache_symlink(queue, tmp_path):
    disk = tmp_path / "other disk"
    original = disk / "samples"
    original.mkdir(parents=True)
    linked = tmp_path / "linked"
    linked.symlink_to(original)
    later = disk / "samples-looks"
    job = Job(
        id="stage2",
        name="training",
        command="./wrapper",
        reads=[str(original / "train"), str(later)],
    )
    queue.write("running", job)
    reasons = readers.conflicts(iter([linked, later]))
    assert len(reasons) == 2
    assert all("running job stage2" in reason for reason in reasons)
    assert str(linked) in reasons[0]
    assert str(later) in reasons[1]
    assert len(readers.conflicts([original / "train/part"])) == 1
    assert not readers.conflicts([disk / "samples-other", army.cache_dir()])


@pytest.mark.parametrize("reads_parent", [True, False])
def test_nested_links_preserve_the_real_parent_but_not_its_siblings(queue, tmp_path, reads_parent):
    real = tmp_path / "real"
    real.mkdir()
    data = tmp_path / "data"
    data.symlink_to(real)
    disk = tmp_path / "disk"
    disk.mkdir()
    (real / "samples").symlink_to(disk)
    samples = data / "samples"
    source, output = (real, samples) if reads_parent else (samples, real)
    queue.add([Job(id="reader", name="first", command="train", reads=[str(source)])])
    assert len(readers.conflicts([output])) == 1
    assert not readers.conflicts([tmp_path / "other"])
    if not reads_parent:
        assert not readers.conflicts([real / "sibling"])


def test_pausing_a_job_during_the_check_keeps_its_samples_in_use(queue, monkeypatch):
    job = Job(id="army", name="first", command="train", reads=[str(army.cache_dir())])
    queue.write("running", job)
    jobs = JobQueue.jobs

    def pause_after_listing(self, state):
        listed = jobs(self, state)
        if state == "queued" and not listed:
            queue.move(job, "running", "queued", "stopped", reason="host paused")
        return listed

    monkeypatch.setattr(JobQueue, "jobs", pause_after_listing)
    reasons = readers.conflicts([policy.cache_dir(), army.cache_dir()])
    assert len(reasons) == 1
    assert "queued job army" in reasons[0]
    assert str(army.cache_dir()) in reasons[0]


def test_changing_a_queued_priority_keeps_its_samples_in_use(queue):
    queue.add([Job(id="policy", name="first", command="train", reads=[str(policy.cache_dir())])])
    queue.path("queued", "policy").rename(queue.root / "queued/policy.json.changing")
    assert len(readers.conflicts([policy.cache_dir()])) == 1


def test_only_local_readers_of_the_same_folder_block_a_rebuild(queue, tmp_path):
    (queue.root / "hosts.toml").write_text('[hosts.here]\n[hosts.there]\naddress = "remote"\n')
    queue.set_paused(["here"], True)
    cache = tmp_path / "cache"
    samples = cache / "samples"
    command = f"reason8 policy train --samples {samples}"
    for state in ("done", "failed"):
        queue.write(state, Job(id=state, name="finished", command=command, reads=[str(samples)]))
    queue.add(
        [
            Job(id="remote", name="train", command=command, hosts=["there"], reads=[str(cache)]),
            Job(id="replay", name="train", command=f"echo {command}", reads=[]),
            Job(id="other", name="other", command="wrapper", reads=[str(cache / "samples-more")]),
            Job(
                id="here",
                name="train",
                command="wrapper",
                hosts=["there", "here"],
                reads=["/remote/cache", str(cache)],
            ),
        ]
    )
    reasons = readers.conflicts([samples])
    assert len(reasons) == 1
    assert "queued job here" in reasons[0]


def test_pausing_a_remote_job_can_make_it_a_local_reader(queue, monkeypatch):
    (queue.root / "hosts.toml").write_text('[hosts.here]\n[hosts.there]\naddress = "remote"\n')
    job = Job(
        id="first", name="first", host="there", command="train", reads=[str(policy.cache_dir())]
    )
    queue.write("running", job)
    assert not readers.conflicts([policy.cache_dir()])
    jobs = JobQueue.jobs

    def pause_after_listing(self, state):
        listed = jobs(self, state)
        if state == "running":
            job.host = None
            queue.move(job, "running", "queued", "stopped", reason="host paused")
        return listed

    monkeypatch.setattr(JobQueue, "jobs", pause_after_listing)
    reasons = readers.conflicts([policy.cache_dir()])
    assert len(reasons) == 1
    assert "queued job first" in reasons[0]


@pytest.mark.parametrize("declaration", [{}, {"reads": ["/other", "relative"]}])
def test_a_legacy_job_keeps_unknown_inputs_through_a_queue_update(queue, declaration):
    (queue.root / "hosts.toml").write_text('[hosts.here]\n[hosts.there]\naddress = "remote"\n')
    for host in ("here", "there"):
        record = {"id": host, "name": "old", "command": "./wrapper", "hosts": [host], **declaration}
        queue.path("queued", host).write_text(json.dumps(record))
    job = queue.claim("here")
    queue.write("running", job)
    reasons = readers.conflicts([policy.cache_dir(), army.cache_dir()])
    assert len(reasons) == 1
    assert "running job here has no absolute sample declaration" in reasons[0]
    assert "--reads" in reasons[0]
    queue.move(job, "running", "done", "ended")
    assert not readers.conflicts([policy.cache_dir()])


def test_a_retried_job_can_read_here_even_after_a_remote_failure(queue):
    (queue.root / "hosts.toml").write_text('[hosts.here]\n[hosts.there]\naddress = "remote"\n')
    job = Job(
        id="first", name="first", host="there", command="train", reads=[str(policy.cache_dir())]
    )
    queue.add([job])
    assert readers.conflicts([policy.cache_dir()])


def test_the_builder_job_protects_the_samples_it_depends_on(built, tmp_path, monkeypatch):
    args, _, _ = setup_candidate(built, tmp_path, monkeypatch)
    args.in_place = False
    queue = JobQueue(default_root())
    (queue.root / "hosts.toml").write_text("[hosts.here]\ngpu = true\n")
    monkeypatch.setattr(run, "uncommitted", lambda: [])
    monkeypatch.setattr(run, "commit", lambda: "abc123")

    def interrupt_wait(queue, job_id):
        raise InterruptedError(job_id)

    monkeypatch.setattr(run.waiting, "wait", interrupt_wait)
    with pytest.raises(InterruptedError):
        run.run_recorded("builder-stage1", plan.make_plan(args), args)
    _, paths, _ = built
    reasons = readers.conflicts([paths["policy samples"], paths["army samples"]])
    assert len(reasons) == 1
    assert str(paths["policy samples"]) in reasons[0]


@pytest.mark.parametrize("state", ["queued", "running"])
def test_remote_job_staging_local_samples_blocks_rebuild_on_fractal(queue, state):
    (queue.root / "hosts.toml").write_text(
        '[hosts.here]\n[hosts.there]\naddress = "remote"\ndata_directory = "~/data"\n'
    )
    staged_job = Job(
        id=f"staged-{state}",
        name="remote-train",
        command="train",
        hosts=["there"],
        host="there" if state == "running" else None,
        reads=["/remote/cache/policy_samples"],
        stage=[{"source": str(policy.cache_dir()), "target": "cache/policy_samples"}],
    )
    unrelated_staged = Job(
        id=f"unrelated-{state}",
        name="remote-script",
        command="train",
        hosts=["there"],
        host="there" if state == "running" else None,
        reads=[str(army.cache_dir())],
        stage=[{"source": "scratch/helper.sh", "target": "scratch/helper.sh"}],
    )
    queue.write(state, staged_job)
    queue.write(state, unrelated_staged)
    reasons = readers.conflicts([policy.cache_dir(), army.cache_dir()])
    assert len(reasons) == 1
    assert f"{state} job staged-{state}" in reasons[0]

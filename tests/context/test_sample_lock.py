from pathlib import Path

import pytest

from reason8.army import training as army
from reason8.context import rebuild, sample_lock
from reason8.jobs.queue import Job, JobQueue, default_root
from reason8.policy import training as policy
from tests.context import test_rebuild

pipeline = test_rebuild.pipeline


@pytest.mark.parametrize(("area", "training"), [("policy", policy), ("army", army)])
def test_training_allows_reuse_but_excludes_replacement(pipeline, monkeypatch, area, training):
    args, paths, calls = pipeline
    args.replace = True
    args.only = area
    assert rebuild.run(args) == 0
    calls.clear()
    cache = paths[f"{area} samples"]
    alias = cache.with_name("alias")
    alias.symlink_to(cache)
    old = cache.stat().st_ino

    def while_reading(*args_to_train, **kwargs):
        assert rebuild.run(args) == 0
        assert not calls
        change_samples(monkeypatch, area)
        with pytest.raises(ValueError, match=f"cannot rebuild {cache}"):
            rebuild.run(args)
        assert not calls
        assert cache.stat().st_ino == old

    monkeypatch.setattr(training, "_train", while_reading)
    training.train(alias, cache.parent / "models", training.Config())
    assert rebuild.run(args) == 0
    assert cache.stat().st_ino != old


@pytest.mark.parametrize("area", ["policy", "army"])
def test_trainers_cannot_enter_during_either_rename(pipeline, monkeypatch, area):
    args, paths, _ = pipeline
    args.replace = True
    args.only = area
    assert rebuild.run(args) == 0
    cache = paths[f"{area} samples"]
    change_samples(monkeypatch, area)
    rename = Path.rename
    seen = []

    def rename_while_training_starts(source, target):
        result = rename(source, target)
        if source == cache or target == cache:
            with pytest.raises(ValueError, match="cannot read .*samples in use"):
                with sample_lock.reading(cache):
                    pytest.fail("training entered during publication")
            seen.append(cache.exists())
        return result

    monkeypatch.setattr(Path, "rename", rename_while_training_starts)
    assert rebuild.run(args) == 0
    assert seen == [False, True]


def test_an_old_training_that_started_after_the_plan_keeps_its_samples(pipeline, monkeypatch):
    args, paths, calls = pipeline
    args.replace = True
    assert rebuild.run(args) == 0
    calls.clear()
    cache = paths["policy samples"]
    old = cache.stat().st_ino
    change_samples(monkeypatch, "policy")
    queue = JobQueue(default_root())
    reader = Job(
        id="old",
        name="first",
        command=f"reason8 policy train --samples {cache}",
        reads=[str(cache)],
    )
    queue.write("running", reader)
    with pytest.raises(ValueError, match="running job old"):
        rebuild.run(args)
    assert not calls
    assert cache.stat().st_ino == old


def test_recheck_before_replacing_catches_old_jobs_added_during_staging(pipeline, monkeypatch):
    args, paths, _ = pipeline
    args.replace = True
    args.only = "army"
    assert rebuild.run(args) == 0
    cache = paths["army samples"]
    old = cache.stat().st_ino
    change_samples(monkeypatch, "army")
    prepare = rebuild.army_samples.prepare
    queue = JobQueue(default_root())
    job = Job(
        id="late", name="first", command=f"reason8 army train --samples {cache}", reads=[str(cache)]
    )

    def start_training_during_build(*args, **kwargs):
        prepare(*args, **kwargs)
        queue.add([job])

    monkeypatch.setattr(rebuild.army_samples, "prepare", start_training_during_build)
    with pytest.raises(ValueError, match="queued job late"):
        rebuild.run(args)
    assert cache.stat().st_ino == old
    queue.move(job, "queued", "done", "finished")
    assert rebuild.run(args) == 0
    assert cache.stat().st_ino != old


def test_concurrent_readers_protect_every_folder_and_release_on_failure(pipeline):
    _, paths, _ = pipeline
    first, second = paths["policy samples"], paths["army samples"]
    first.parent.mkdir(parents=True, exist_ok=True)
    with sample_lock.reading([first, second]), sample_lock.reading(second):
        for folder in (first, second):
            with pytest.raises(ValueError, match="cannot rebuild"):
                with sample_lock.publishing(folder, folder):
                    pytest.fail("writer entered while reading")

    with sample_lock.publishing(second, second):
        with pytest.raises(ValueError, match="cannot read"):
            with sample_lock.reading([first, second]):
                pytest.fail("reader entered during first build")
        with sample_lock.publishing(first, first):
            assert not first.exists()


def change_samples(monkeypatch, area):
    inputs = rebuild.sample_inputs

    def changed(step, table):
        original = inputs(step, table)
        if step == f"{area} samples":
            return {**original, "selection": "changed"}
        return original

    monkeypatch.setattr(rebuild, "sample_inputs", changed)


def test_dispatcher_cannot_admit_an_old_trainer_between_check_and_swap(pipeline, monkeypatch):
    args, paths, _ = pipeline
    args.replace = True
    args.only = "army"
    assert rebuild.run(args) == 0
    queue = JobQueue(default_root())
    (queue.root / "hosts.toml").write_text("[hosts.here]\n")
    cache = paths["army samples"]
    change_samples(monkeypatch, "army")
    original = sample_lock.swap_in
    checked = []

    def swap(built, target):
        if target == cache:
            with queue.try_lock("here") as can_launch:
                checked.append(can_launch)
        original(built, target)

    monkeypatch.setattr(sample_lock, "swap_in", swap)
    assert rebuild.run(args) == 0
    assert checked == [False]
    with queue.try_lock("here") as can_launch:
        assert can_launch

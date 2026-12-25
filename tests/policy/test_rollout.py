import numpy as np
import torch

from reason8.policy import export, rollout, samples


def test_draw_answer_keeps_answers_of_five_percent():
    probabilities = torch.tensor([[0.04, 0.04, 0.92], [0.04, 0.06, 0.90]])
    generator = torch.Generator().manual_seed(0)
    drawn = [rollout.draw_answer(probabilities, generator) for _ in range(200)]
    assert all(int(row[0]) == 2 for row in drawn)  # only the answer of 92% reaches 5%
    assert {int(row[1]) for row in drawn} == {1, 2}  # 6% is kept, 4% is excluded


def test_draw_answer_uses_full_masked_distribution_when_none_reaches_five_percent():
    probabilities = torch.tensor([0.04] * 10 + [0.02] * 30 + [0.0]).repeat(64, 1)
    expected = torch.multinomial(probabilities, 1, generator=torch.Generator().manual_seed(0))
    drawn = rollout.draw_answer(probabilities, torch.Generator().manual_seed(0))
    assert torch.equal(drawn, expected.squeeze(1))


def test_batch_lengths_follow_the_stop_answers():
    stops = np.array([[1, -1, -1], [0, 0, 1], [0, 0, -1]])
    what = np.array([[3, -1, -1], [1, 1, 1], [2, 2, -1]])
    assert rollout.batch_lengths(stops, what).tolist() == [1, 3, 2]


def test_checks_without_orders_are_no_batches_to_compare(tmp_path):
    for number, first_answers in enumerate([[3, -1], [-1, 4]]):
        chunk = tmp_path / "validation" / f"part-{number}"
        chunk.mkdir(parents=True)
        for name in rollout.ARRAYS:
            np.save(chunk / f"{name}.npy", np.zeros((2, 2), np.int16))
        what = np.array([[answer, -1] for answer in first_answers], np.int16)
        np.save(chunk / "orders_what.npy", what)
        np.save(chunk / "orders_dx.npy", np.array([[number, 0], [number + 10, 0]], np.int16))
    arrays = rollout.load_steps(tmp_path, "validation", parts=2, limit=None)
    assert arrays["orders_what"][:, 0].tolist() == [3, 4]
    assert arrays["orders_dx"][:, 0].tolist() == [0, 11]  # the other arrays follow
    lengths = rollout.batch_lengths(arrays["orders_stop"], arrays["orders_what"])
    assert lengths.tolist() == [1, 1]


def test_rollout_gives_batches_of_the_samples_shape():
    model, inputs = export.synthetic_model()
    arrays = export.synthetic_batch(inputs, 6)
    arrays["mask"] = np.zeros(6, np.int16)
    arrays["builder_kind"] = np.zeros(6, np.int8)
    inputs = {**inputs, "answers": [*inputs["answers"][:-1], samples.UNKNOWN]}
    inputs["masks"] = [list(range(len(inputs["answers"])))]
    found = rollout.rollout(model, arrays, inputs, seed=1)
    assert found["what"].shape == (6, samples.SEQUENCE)
    lengths = (found["what"] >= 0).sum(1)
    assert (lengths >= 1).all()
    # an order is decided only after the one before it
    for row, length in enumerate(lengths):
        assert (found["what"][row, :length] >= 0).all() and (found["what"][row, length:] < 0).all()


def test_rollout_encodes_each_batch_only_once(monkeypatch):
    model, inputs = export.synthetic_model()
    arrays = export.synthetic_batch(inputs, 6)
    arrays["mask"] = np.zeros(6, np.int16)
    arrays["builder_kind"] = np.zeros(6, np.int8)
    inputs = {**inputs, "answers": [*inputs["answers"][:-1], samples.UNKNOWN]}
    inputs["masks"] = [list(range(len(inputs["answers"])))]
    calls = 0
    original_encode = model.encode

    def counted_encode(batch):
        nonlocal calls
        calls += 1
        return original_encode(batch)

    monkeypatch.setattr(model, "encode", counted_encode)
    rollout.rollout(model, arrays, inputs, seed=1, batch_size=4, device="cpu")
    assert calls == 2  # 6 steps in batches of 4 -> 2 encode calls total

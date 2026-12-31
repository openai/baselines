from baselines.deepq.replay_buffer import PrioritizedReplayBuffer


def test_proportional_sampling_includes_last_transition(monkeypatch):
    monkeypatch.setattr("random.random", lambda: 0.5)
    buffer = PrioritizedReplayBuffer(4, alpha=1.0)
    for i in range(4):
        buffer.add(i, 0, 0, i + 1, False)
        # Equal priorities put one transition in each sampling interval.
        assert buffer._sample_proportional(i + 1) == list(range(i + 1))

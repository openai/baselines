# A2C

- Original paper: https://arxiv.org/abs/1602.01783
- Baselines blog post: https://blog.openai.com/baselines-acktr-a2c/
- `python -m baselines.run --alg=a2c --env=PongNoFrameskip-v4` runs the algorithm for 40M frames = 10M timesteps on an Atari Pong. See help (`-h`) for more options
- also refer to the repo-wide [README.md](../../README.md#training-models)

## Files

- [run.py](../run.py) selects A2C with `--alg=a2c` and calls `learn`.
- [a2c.py](a2c.py) implements `learn` and the `Model` used for sampling and training.
- [runner.py](runner.py) collects batches of experience from the environment.
- [policies.py](../common/policies.py) builds the policy with `build_policy`.
- [models.py](../common/models.py) defines the network builders, including `mlp`, `cnn` and `lstm`.

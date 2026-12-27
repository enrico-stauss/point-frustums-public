"""A JAX training that expmgr runs, stops and resumes: a small Flax network, trained with Optax, learns sin(x)."""

import argparse
import dataclasses
import os
import time
import tomllib

import expmgr
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization
from jax.experimental import multihost_utils

COMMITTED = "COMMITTED"  # `complete` of [adapter.checkpoints] in expmgr.toml


@dataclasses.dataclass
class Config:
    steps: int = 600
    lr: float = 0.01
    batch_size: int = 32
    hidden: int = 32
    eval_every: int = 50  # evaluates and saves a checkpoint
    sleep: float = 0.05  # seconds per step: a toy is too fast to watch


class Network(nn.Module):
    hidden: int

    @nn.compact
    def __call__(self, x):
        return nn.Dense(1)(nn.tanh(nn.Dense(self.hidden)(x)))


def save(state: dict, step: int) -> None:
    """A directory per step. Its marker comes last: a kill while it is written leaves one that no resume takes"""
    directory = os.path.join(os.environ["EXPMGR_RUN_DIR"], "checkpoints", f"step_{step}")
    if os.path.exists(os.path.join(directory, COMMITTED)):
        return
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "state.msgpack"), "wb") as fp:
        fp.write(serialization.to_bytes(state))
    with open(os.path.join(directory, COMMITTED), "wb"):
        pass


def any_process(asked: bool) -> bool:
    """Whether any process is asked to stop. The signal does not reach all of them at the same step, and one that leaves
    the loop alone lets the others wait for it forever"""
    return asked if jax.process_count() == 1 else bool(multihost_utils.process_allgather(np.asarray(asked)).any())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    with open(parser.parse_args().config, "rb") as fp:
        config = Config(**tomllib.load(fp))
    network, optimizer = Network(config.hidden), optax.adam(config.lr)
    params = network.init(jax.random.key(0), jnp.zeros((1, 1)))
    state = {"step": 0, "params": params, "optimizer": optimizer.init(params)}
    grid = jnp.linspace(-3, 3, 100)[:, None]

    @jax.jit
    def loss_of(params, x):
        return jnp.mean((network.apply(params, x) - jnp.sin(x)) ** 2)

    @jax.jit
    def update(params, moments, x):
        loss, gradients = jax.value_and_grad(loss_of)(params, x)
        changes, moments = optimizer.update(gradients, moments, params)
        return optax.apply_updates(params, changes), moments, loss

    main_process = jax.process_index() == 0
    with expmgr.run(total_steps=config.steps, eval_every_steps=config.eval_every, main=main_process) as run:
        run.log_config(config)
        if run.resume:
            with open(os.path.join(run.resume, "state.msgpack"), "rb") as fp:
                state = serialization.from_bytes(state, fp.read())
            run.resumed(state["step"])
        step, stop = state["step"], False
        while step < config.steps and not stop:
            x = jax.random.uniform(jax.random.key(step), (config.batch_size, 1), minval=-3, maxval=3)
            params, moments, loss = update(state["params"], state["optimizer"], x)
            step += 1
            state = {"step": step, "params": params, "optimizer": moments}
            run.log({"loss/train": loss}, step)
            stop = any_process(run.should_stop)  # kept: asked again, it may have changed in one process only
            if stop:
                run.stop()  # recorded as interrupted, also if only another process got the signal
            if step % config.eval_every == 0:
                with run.evaluating(step):
                    run.log({"loss/val": loss_of(params, grid)}, step)
                if main_process:
                    save(state, step)
            time.sleep(config.sleep)
        if main_process:
            save(state, step)


if __name__ == "__main__":
    main()

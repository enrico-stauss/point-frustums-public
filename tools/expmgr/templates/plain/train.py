"""A training in plain Python that expmgr runs, stops and resumes: gradient descent finds the line y = 3x + 2."""

import argparse
import json
import os
import random
import time
import tomllib

import expmgr


def save(state: dict) -> None:
    """A checkpoint gets its name once it is whole: a kill while it is written leaves only the .tmp file"""
    path = os.path.join(os.environ["EXPMGR_RUN_DIR"], "checkpoints", f"step={state['step']}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as fp:
        json.dump(state, fp)
    os.replace(path + ".tmp", path)


def errors(state: dict, xs: list[float]) -> list[float]:
    return [state["slope"] * x + state["offset"] - (3 * x + 2) for x in xs]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    with open(parser.parse_args().config, "rb") as fp:
        config = tomllib.load(fp)
    state = {"step": 0, "slope": 0.0, "offset": 0.0}
    with expmgr.run(total_steps=config["steps"], eval_every_steps=config["eval_every"]) as run:
        if run.resume:
            with open(run.resume, encoding="utf-8") as fp:
                state = json.load(fp)
            run.resumed(state["step"])
        while state["step"] < config["steps"] and not run.should_stop:
            xs = [random.uniform(-1, 1) for _ in range(16)]
            wrong = errors(state, xs)
            state["slope"] -= config["lr"] * sum(e * x for e, x in zip(wrong, xs)) / len(xs)
            state["offset"] -= config["lr"] * sum(wrong) / len(xs)
            state["step"] += 1
            run.log({"loss/train": sum(e * e for e in wrong) / len(xs)}, state["step"])
            if state["step"] % config["eval_every"] == 0:
                with run.evaluating(state["step"]):
                    wrong = errors(state, [i / 10 for i in range(-10, 11)])
                    run.log({"loss/val": sum(e * e for e in wrong) / len(wrong)}, state["step"])
                save(state)
            time.sleep(config["sleep"])
        save(state)


if __name__ == "__main__":
    main()

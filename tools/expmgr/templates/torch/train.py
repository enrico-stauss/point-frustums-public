"""A PyTorch training that expmgr runs, stops and resumes: a small network learns sin(x). It runs as one process or, under
`torchrun`, as several (`[adapter].train` in expmgr.toml has both commands)."""

import argparse
import os
import time
import tomllib

import expmgr
import torch
import torch.distributed as dist


def any_process(asked: bool, device: torch.device) -> bool:
    """Whether any process is asked to stop. The signal does not reach all of them at the same step, and one that leaves
    the loop alone lets the others wait for it forever. Where a step takes milliseconds, ask every n-th one"""
    if not dist.is_initialized():
        return asked
    flag = torch.tensor(int(asked), device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item())


def save(state: dict) -> None:
    """A checkpoint gets its name once it is whole: a kill while it is written leaves only the .tmp file"""
    path = os.path.join(os.environ["EXPMGR_RUN_DIR"], "checkpoints", f"step={state['step']}.pt")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    with open(parser.parse_args().config, "rb") as fp:
        config = tomllib.load(fp)
    rank, device = int(os.environ.get("RANK", "0")), torch.device(config["device"])
    if "RANK" in os.environ:  # started by torchrun
        if device.type == "cuda":  # a GPU per process, before anything uses the default one
            device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
            torch.cuda.set_device(device)
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(1, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1)).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=config["lr"], momentum=0.9)
    trained = torch.nn.parallel.DistributedDataParallel(model) if dist.is_initialized() else model

    def loss_of(network: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.mse_loss(network(x.to(device)), torch.sin(x).to(device))

    # Records on rank 0 only; every process gets `resume` and `should_stop`
    with expmgr.run(total_steps=config["steps"], eval_every_steps=config["eval_every"]) as run:
        step, stop = 0, False
        if run.resume:
            state = torch.load(run.resume, map_location=device)
            step = state["step"]
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            run.resumed(step)
        data = torch.Generator().manual_seed(1000 * step + rank)  # other batches per process and after a resume
        while step < config["steps"] and not stop:
            loss = loss_of(trained, 6 * torch.rand(config["batch_size"], 1, generator=data) - 3)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            step += 1
            run.log({"loss/train": loss.detach()}, step)
            stop = any_process(run.should_stop, device)  # kept: asked again, it may have changed in one process only
            if stop:
                run.stop()  # recorded as interrupted, also if only another process got the signal
            if step % config["eval_every"] == 0:
                with run.evaluating(step), torch.no_grad():
                    run.log({"loss/val": loss_of(model, torch.linspace(-3, 3, 100)[:, None])}, step)
                if rank == 0:
                    save({"step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict()})
            time.sleep(config["sleep"])
        if rank == 0:
            save({"step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict()})
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

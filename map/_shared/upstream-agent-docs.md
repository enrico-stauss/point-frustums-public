# Upstream agent docs - what applies here

Factory reference: the parts of upstream agent guidance that apply to this repo. Linked, summarized, not copied. Read 2026-12-08.

## PyTorch

Source: [pytorch/pytorch `AGENTS.md`](https://github.com/pytorch/pytorch/blob/main/AGENTS.md) (a symlink to its `CLAUDE.md`; last changed 2026-11-17, `798d26b`), and the nested [`torch/distributed/AGENTS.md`](https://github.com/pytorch/pytorch/blob/main/torch/distributed/AGENTS.md).

Applies here, adapted:

- **Tensor tests compare with tolerances, over parametrized inputs and devices.** PyTorch uses its own `TestCase.assertEqual`, `@parametrize` and `instantiate_device_type_tests`. Those are PyTorch-internal; here the equivalent is pytest with `torch.testing.assert_close`, `@pytest.mark.parametrize`, and a device list that includes `"mps"`/`"cuda"` only when available (`test/ops/test_segment_attention.py`). Name device cases so `-k "not mps and not metal and not accelerator"` deselects them.
- **Kernels are tested against a reference.** Every custom op has a dense or float64 reference in the tests (segment attention vs dense attention, Metal vs the CPU extension, Sinkhorn vs POT). Keep that pattern for new ops.
- **Don't silence lint; fix it.** Upstream forbids `# noqa: S101` on asserts because `python -O` strips them: raise `AssertionError` (or a better exception) instead. Lint here is the pre-commit ruff + pycln, line length 120 (`pyproject.toml`).
- **Coding style.** Few comments, only for non-local context; no one-use 1-2 line helpers; explicit state (no dynamic `setattr`/`getattr` fields); match existing patterns; ASCII in new comments; prefer the simpler implementation.
- **Environment.** If a tool is missing, look for `.venv` at the repo root (here: the main checkout's, through uv, see [run-python](../processes/run-python.md)); don't install alternatives, ask.
- **Commits.** Commit only when asked; no bullet list of changes; explain the root cause for bug fixes and say how it was tested, with the literal commands. (Upstream asks to disclose AI authorship in the PR; this repo's hard rule 1 forbids attribution trailers, so disclosure happens only where the user chooses, e.g. a credits line in a README.)
- **Scratch space.** Upstream uses a git-ignored `agent_space/`; here use the session scratchpad, or `training_logs/` for anything that must survive.
- **Accelerator-generic code** (from `torch/distributed/AGENTS.md`): no CUDA-only assumptions, bounded waits instead of sleeps, `torch.load(..., weights_only=True)` for checkpoints where possible. This repo trains on MPS; its CUDA paths are tested by hand on a Colab T4, not in CI (see [the uncertainty](../uncertainties/2026-12-08-cuda-paths-untested.md)).

Does not apply: `spin`/`lintrunner`, ghstack, `.pyi.in` stubs, Dynamo config patching, `trace_structured`, `cuda::ptx`, the GitHub AI policy for PyTorch's own tracker.

## PyTorch Lightning

No `AGENTS.md` or `CLAUDE.md` at the root of Lightning-AI/pytorch-lightning (checked 2026-12-08). Nothing to adopt.

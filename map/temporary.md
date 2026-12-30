# Temporary by intent

Everything kept on purpose for a while, with the condition that ends it. Code that belongs to an entry carries the
comment `TEMPORARY: see map/temporary.md`. Rule: [code-quality](processes/code-quality.md), all code, rule 3.

When a PR merges into `main`, the agent reads this list and opens a cleanup PR for every entry whose condition is
met; the cleanup removes the entry and its markers.

| Since | What | Where | Remove when |
|---|---|---|---|
| 2026-12-16 | `stream_sync --parts` stays an alias of `--groups` | `point_frustums/utils/stream_sync.py` (`main`) | no script or note of the user calls `stream_sync --parts` (ask once step 3b is merged) |
| 2026-12-16 | The test of a bucket view is skipped on Windows: litdata joins the remote chunk path with `os.path.join` (S3 key with a backslash) | `test/dataloaders/test_sampling.py` (`test_a_fraction_view_of_a_bucket_reads_its_chunks`) | a litdata release builds remote paths with `/` (still `os.path.join` in 0.2.78, `streaming/downloader.py`) |
| 2026-12-21 | A Windows server refuses trainings on a host (`start --on`, and the prepare of one placed there): the path mapping keeps `\` after a mapped prefix and `;` in PYTHONPATH, and rsync reads `C:\...` as a remote host | `tools/expmgr/src/executor/ssh_host/mod.rs` (`WINDOWS_SERVER`, `refuses_trainings`), `ssh_host/prepare.rs` (`prepare_run`), test `a_windows_server_runs_no_training_on_a_host` | Windows server support for ssh-host: `Mapper` turns separators into `/`, PYTHONPATH is built with `:` for the host, rsync gets paths it reads as local (e.g. `/c/...` under Git Bash or cwd-relative) |
| 2026-12-20 | The ssh-host tests that run the agent are skipped on Windows: `remote.py` needs POSIX sessions and process groups (`start_new_session`, `pass_fds`, `killpg`), which every host has (Linux), while the server's `Local` transport stands in for the host on the test machine | `tools/expmgr/tests/ssh_host.rs` (`#[cfg(unix)]` tests) | the tests can reach a Linux host from the Windows runner (WSL or an ssh service in CI), or the user decides to drop the Windows run of them |
| 2026-12-22 | CI on Windows runs oneDNN without Intel AMX (`ONEDNN_MAX_CPU_ISA=AVX512_CORE_FP16`): some GitHub runners with a Xeon 8573C announce AMX with no tile palette (CPUID 0x1D), and bfloat16 products (`torch.optim.Muon`) crashed there with an illegal instruction (exit code 132) | `.github/actions/python-env/action.yml` | [runner-images#14483](https://github.com/actions/runner-images/issues/14483) is fixed, or the locked torch has a oneDNN that checks the palettes (not in torch 2.16, oneDNN 3.14.1) |
| 2026-12-30 | Chrome runs without random local ports in the browser checks (`--disable-features=TcpPortRandomizationWin`): Windows refuses one now and then, and a single request of a page fails with `net::ERR_NO_BUFFER_SPACE` ([crbug.com/572515601](https://crbug.com/572515601)) | `tools/expmgr/dev/browser.py` (`main`) | the Chrome of the Windows runner image retries such a connect (`kRetryRandomPortConnectWin` in its `net/base/features.cc`; not in 159.0.8154.59) |

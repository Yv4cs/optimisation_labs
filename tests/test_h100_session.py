"""Runs scripts/h100_session.sh from start to finish in a temporary copy, with stand-ins for the GPU and the engines."""

import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import pytest

REPO = Path(__file__).parent.parent
MEASUREMENTS = [  # in the order of the plan
    "accuracy --exp h100_qwen3-8b_vllm_bf16",
    "accuracy --exp h100_qwen3-8b_vllm_fp8",
    "accuracy --exp h100_qwen3-8b_vllm_bf16",
    "accuracy --report",
    "runner --exp h100_qwen3-8b_vllm_fp8_poisson",
    "runner --exp h100_qwen3-8b_vllm_bf16_poisson",
    "runner --exp h100_qwen3-8b_vllm_fp8_batch",
    "runner --exp h100_qwen3-embedding-0.6b_bf16",
    "runner --exp h100_qwen3-8b_trtllm_fp8_graphs",
]
SMOKE = "runner --exp h100_qwen3-8b_vllm_fp8_poisson --smoke"

STUBS = {
    "nvidia-smi": """case "$*" in
  *-pl*) exit 4 ;;
  *memory.used*) echo 3 ;;
  *name*) echo "${FAKE_GPU:-NVIDIA H100 80GB HBM3}" ;;
  *) echo 700.00 ;;
esac""",
    "pkill": "exit 1",
    "ps": "echo 600",  # the pod has been up, and billing, for 10 minutes
    "apt-get": "exit 0",
    "sudo": '"$@"',
    # `uv venv` creates a python that logs the modules it is asked to run and fails for the config in $FAIL.
    "uv": """case "$*" in
  "venv "*) for dir; do :; done; mkdir -p "$dir/bin"; cp "$STUBS/fake-python" "$dir/bin/python" ;;
  "pip freeze "*) printf 'vllm==0.33.0\\ntensorrt-llm==1.2.1\\n' ;;
esac""",
    "fake-python": """[ "$1" = -m ] || exit 0
echo "$*" >>"$CALLS"
if [ -n "${FAIL:-}" ] && [[ "$*" == *"$FAIL"* ]]; then exit 1; fi
mkdir -p "$RESULTS" && echo "$*" >>"$RESULTS/runs.jsonl" """,
}


@pytest.fixture
def session(tmp_path):
    repo, stubs = tmp_path / "repo", tmp_path / "stubs"
    for name in ("scripts", "configs"):
        shutil.copytree(REPO / name, repo / name)
    shutil.copy(REPO / "requirements-kaggle.txt", repo)
    stubs.mkdir()
    for name, body in STUBS.items():
        (stubs / name).write_text(f"#!/usr/bin/env bash\n{body}\n")
        (stubs / name).chmod(0o755)
    calls = tmp_path / "calls"

    def run(*args, **env):
        calls.write_text("")
        done = subprocess.run(
            ["bash", str(repo / "scripts/h100_session.sh"), *args],
            env={
                **os.environ,
                "PATH": f"{stubs}:{os.environ['PATH']}",
                "HOME": str(tmp_path),
                "HF_HOME": str(tmp_path / "hf"),
                "VENVS": str(tmp_path / "venvs"),
                "OUT": str(tmp_path),
                "STUBS": str(stubs),
                "CALLS": str(calls),
                **env,
            },
            capture_output=True,
            text=True,
            timeout=120,
        )
        ran = [
            line.removeprefix("-m infer_lab.").replace("configs/experiments/", "").replace(".yaml", "")
            .replace(" --results results", "")
            for line in calls.read_text().splitlines()
            if "env_info" not in line
        ]
        return done, ran

    run.archive = tmp_path / "infer-lab-h100.tar.gz"
    return run


def test_a_session_runs_every_step_once_and_packs_the_results(session):
    done, ran = session()
    assert done.returncode == 0, done.stdout + done.stderr
    assert ran == [SMOKE, *MEASUREMENTS]
    assert "STILL BILLING" in done.stdout
    with tarfile.open(session.archive) as tar:
        names = tar.getnames()
    assert {"results/runs.jsonl", "results/session/h100/session.log", "env/lock-h100-vllm.txt"} <= set(names)
    assert len(names) == len(set(names))

    done, ran = session()  # a second start finds everything done
    assert done.returncode == 0 and ran == []


def test_a_failed_measurement_does_not_stop_the_others_and_is_repeated_next_time(session):
    done, ran = session(FAIL="fp8_batch")
    assert done.returncode == 1
    assert ran == [SMOKE, *MEASUREMENTS]
    done, ran = session()
    assert done.returncode == 0 and ran == ["runner --exp h100_qwen3-8b_vllm_fp8_batch"]


def test_a_failed_smoke_run_ends_the_session_before_the_measurements(session):
    done, ran = session(FAIL="--smoke")
    assert done.returncode == 1
    assert ran == [SMOKE]
    assert session.archive.exists()


def test_steps_that_no_longer_fit_in_the_budget_are_skipped(session):
    done, ran = session(MAX_MINUTES="28")  # less 10 already used and 3 in reserve: too few for the 18-minute sweeps
    assert done.returncode == 1
    assert not any("poisson" in r for r in ran if r != SMOKE)
    assert "accuracy --report" in ran and "poisson-fp8: SKIPPED" in done.stdout


def test_the_budget_in_dollars_sets_the_time_limit(session):
    done, _ = session("--list", MAX_MINUTES="", BUDGET_USD="10", PRICE_USD_PER_HOUR="4")
    assert "the limit is 150 min" in done.stdout


def test_it_refuses_another_gpu(session):
    done, ran = session(FAKE_GPU="Tesla T4")
    assert done.returncode == 1 and ran == [] and "expected an H100" in done.stdout


def test_dry_run_keeps_its_results_apart(session):
    done, ran = session("--dry-run", FAKE_GPU="Tesla T4")
    assert done.returncode == 0, done.stdout + done.stderr
    assert len(ran) == 8 and all(r.endswith("/smoke/dry-run") or "/smoke/dry-run --" in r for r in ran)
    assert "BILLING" not in done.stdout


def test_a_time_limit_stops_the_server_too(tmp_path):
    """SIGTERM, which `timeout` sends, must reach the server: it runs in a process group of its own."""
    fake = tmp_path / "vllm"
    fake.write_text(f"#!/usr/bin/env bash\necho $$ >{tmp_path}/server.pid\nexec sleep 60\n")
    fake.chmod(0o755)
    code = (
        "import sys; from pathlib import Path; from infer_lab.config import load_experiment;"
        "from infer_lab.server import ServerGroup;"
        "ServerGroup(load_experiment(sys.argv[1]), Path(sys.argv[2])).__enter__()"
    )
    config = REPO / "configs/experiments/t4_qwen3b_fp16.yaml"
    client = subprocess.Popen(
        [sys.executable, "-c", code, str(config), str(tmp_path / "log")],
        env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"},
    )
    pid_file = tmp_path / "server.pid"
    deadline = time.monotonic() + 20
    while not (pid_file.exists() and pid_file.read_text().strip()) and time.monotonic() < deadline:
        time.sleep(0.05)
    client.terminate()
    assert client.wait(timeout=20) == 143
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_file.read_text()), 0)

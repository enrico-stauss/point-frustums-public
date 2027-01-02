"""The GCP plugin against a fake `gcloud`, which answers what the real one printed (596.0.2, 2027-01-02)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

PLUGIN = Path(__file__).parents[2] / "plugins/gcp/gcp.py"
pytestmark = pytest.mark.skipif(os.name == "nt", reason="the fake gcloud is a script with a #! line")

FIELDS = {"project": "p", "zone": "europe-west4-a", "instance": "vm1"}
API = "https://www.googleapis.com/compute/v1/projects/p/zones/europe-west4-a"
RUNNING = {
    "status": "RUNNING",
    "zone": API,
    "machineType": f"{API}/machineTypes/n1-standard-4",
    "lastStartTimestamp": "2027-01-01T12:56:57.727-08:00",
    "networkInterfaces": [{"networkIP": "10.0.0.2", "accessConfigs": [{"natIP": "203.0.113.7"}]}],
    "guestAccelerators": [{"acceleratorCount": 1, "acceleratorType": f"{API}/acceleratorTypes/nvidia-tesla-t4"}],
    "scheduling": {"provisioningModel": "SPOT"},
    "disks": [{"diskSizeGb": "50"}, {"diskSizeGb": "300"}],
}

FAKE = """#!{python}
import json, sys
open({calls!r}, "a").write(json.dumps(sys.argv[1:]) + "\\n")
world = json.load(open({world!r}))
said = world.get(sys.argv[4], world.get("*"))
sys.stderr.write(said.get("stderr", ""))
print(json.dumps(said.get("stdout", [])))
sys.exit(said.get("exit", 0))
"""


@pytest.fixture
def gcloud(tmp_path):
    """Runs a verb of the plugin; `world` maps a VM (or `*`) to what gcloud answers for it."""

    def run(verb, world, fields=None, machines=None):
        (tmp_path / "world").write_text(json.dumps(world))
        program = tmp_path / "gcloud"
        program.write_text(
            FAKE.format(python=sys.executable, calls=str(tmp_path / "calls"), world=str(tmp_path / "world"))
        )
        program.chmod(0o755)
        machine = {"id": "a", "fields": {**FIELDS, **(fields or {})}}
        request = (
            {"protocol": 1, "machines": machines or [machine]}
            if verb == "status"
            else {"protocol": 1, "machine": machine}
        )
        env = {**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}"}
        done = subprocess.run(
            [sys.executable, str(PLUGIN), verb],
            input=json.dumps(request),
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert done.stderr == ""
        calls = [json.loads(line) for line in (tmp_path / "calls").read_text().splitlines()]
        return json.loads(done.stdout), calls

    return run


def test_a_running_vm_and_its_address(gcloud):
    answer, calls = gcloud("status", {"vm1": {"stdout": RUNNING}})
    vm = answer["machines"]["a"]
    assert (vm["state"], vm["address"], round(vm["since"])) == ("running", "203.0.113.7", 1798837018)
    assert (
        vm["details"]["gpu"] == "1 x nvidia-tesla-t4"
        and vm["details"]["spot"] == "yes"
        and vm["details"]["disks"].startswith("350 GB")
    )
    assert calls == [
        ["compute", "instances", "describe", "vm1", "--project=p", "--zone=europe-west4-a", "--format=json"]
    ]
    answer, _ = gcloud("status", {"vm1": {"stdout": RUNNING}}, {"internal_ip": "yes"})
    assert answer["machines"]["a"]["address"] == "10.0.0.2"


@pytest.mark.parametrize(
    ("google", "state"),
    [
        ("TERMINATED", "stopped"),
        ("STAGING", "starting"),
        ("STOPPING", "stopping"),
        ("PENDING_STOP", "stopping"),
        ("REPAIRING", "unknown"),
        ("NEW", "unknown"),
    ],
)
def test_states(gcloud, google, state):
    answer, _ = gcloud("status", {"vm1": {"stdout": {**RUNNING, "status": google}}})
    assert answer["machines"]["a"]["state"] == state and "address" not in answer["machines"]["a"]


def test_one_vm_that_fails_does_not_hide_the_others(gcloud):
    gone = "ERROR: (gcloud.compute.instances.describe) Could not fetch resource:\n - The resource 'projects/p/zones/z/instances/gone' was not found\n"
    machines = [{"id": i, "fields": {**FIELDS, "instance": i}} for i in ("vm1", "gone", "asleep", "inside")]
    inside = {**RUNNING, "networkInterfaces": [{"networkIP": "10.0.0.2"}]}
    world = {
        "vm1": {"stdout": RUNNING},
        "gone": {"stderr": gone, "exit": 1},
        "asleep": {"stdout": {**RUNNING, "status": "SUSPENDED"}},
        "inside": {"stdout": inside},
    }
    said = gcloud("status", world, machines=machines)[0]["machines"]
    assert said["vm1"]["state"] == "running"
    assert said["gone"]["error"]["code"] == "config" and "state" not in said["gone"]
    assert "resume" in said["asleep"]["error"]["message"]
    assert "internal_ip" in said["inside"]["error"]["message"]


@pytest.mark.parametrize(
    ("code", "stderr"),
    [
        (
            "capacity",
            "The zone 'projects/p/zones/europe-west4-a' does not have enough resources available to fulfill the request.",
        ),
        ("capacity", "ZONE_RESOURCE_POOL_EXHAUSTED_WITH_DETAILS: try later"),
        ("quota", "Quota 'GPUS_ALL_REGIONS' exceeded.  Limit: 1.0 globally."),
        (
            "auth",
            "There was a problem refreshing your current auth tokens: Reauthentication failed. Please run: $ gcloud auth login",
        ),
        ("auth", "You do not currently have an active account selected."),
        ("auth", "HTTPError 403: Required 'compute.instances.start' permission for 'projects/p'"),
        ("busy", "The resource 'projects/p/zones/z/instances/vm1' is not ready"),
        ("other", "Internal error"),
    ],
)
def test_the_codes_of_errors(gcloud, code, stderr):
    hint = "WARNING: Please use Python 3.11.\nTo reinstall gcloud, run: gcloud components reinstall\n\n"
    account = " This command is authenticated as somebody@example.com which is the active account\n"
    answer, calls = gcloud(
        "start", {"*": {"stderr": f"{hint}ERROR: (gcloud.compute.instances.start) {stderr}{account}", "exit": 1}}
    )
    assert answer["error"]["code"] == code and "example.com" not in answer["error"]["message"]
    assert answer["error"]["message"].startswith(stderr[:20]), "the hint is cut"
    assert calls[0][2:4] == ["start", "vm1"]


def test_start_and_stop(gcloud):
    for verb in ("start", "stop"):
        answer, calls = gcloud(verb, {"vm1": {}})
        assert answer == {"ok": True} and calls[-1][2] == verb

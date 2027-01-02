"""
The state, start and stop of Google Compute Engine VMs for expmgr (protocol 1, see "Machines of a provider" in expmgr's
README). Calls the user's own `gcloud` with its sign-in; standard library only.
"""

import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

# A service has a short PATH: where the installers put gcloud
PLACES = ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/snap/bin", "~/google-cloud-sdk/bin"]

# https://docs.cloud.google.com/compute/docs/instances/instance-lifecycle
STATES = {
    # Flex-start: it waits for free capacity
    "PENDING": "starting",
    "PROVISIONING": "starting",
    "STAGING": "starting",
    "RUNNING": "running",
    "PENDING_STOP": "stopping",
    "STOPPING": "stopping",
    "DEPROVISIONING": "stopping",
    "STOPPED": "stopped",
    "TERMINATED": "stopped",
    # Google repairs its host: it comes back by itself
    "REPAIRING": "unknown",
}

# The first match counts: a capacity error may name a quota page, a 403 may name the sign-in
CODES = [
    ("capacity", r"RESOURCE_POOL_EXHAUSTED|STOCKOUT|does not have enough resources|resource_availability"),
    ("quota", r"quota[ _']?(exceeded|.{0,120}exceeded)"),
    (
        "auth",
        r"gcloud auth login|reauthenticat|invalid_grant|active account selected|Required '[\w.]+' permission|HTTPError 401",
    ),
    ("config", r"was not found|HTTPError 404|has not been used in project|billing|invalid value|is not a valid"),
    ("busy", r"resourceNotReady|is not ready"),
]


class Failure(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def failure(stderr):
    """What gcloud says went wrong; without the account, which it names in many errors."""
    text = re.sub(r"\s*This command is authenticated as .*", "", stderr, flags=re.DOTALL)
    text = re.sub(r"[\w.+-]+@[\w-]+\.[\w.-]+", "<account>", text)
    # Hints about its installation may come first
    text = re.sub(r"^.*?ERROR: (\([\w.-]+\) )?", "", text, count=1, flags=re.DOTALL)
    text = " ".join(text.split())[:600] or "gcloud failed without a message"
    for code, pattern in CODES:
        if re.search(pattern, text, re.IGNORECASE | re.DOTALL):
            return Failure(code, text)
    return Failure("other", text)


def gcloud(*args):
    # No empty entry: it would stand for the current directory
    places = [*os.environ.get("PATH", "").split(os.pathsep), *map(os.path.expanduser, PLACES)]
    path = os.pathsep.join(filter(None, places))
    program = shutil.which("gcloud", path=path)
    if program is None:
        raise Failure(
            "config", "gcloud is not installed for the server's user: https://cloud.google.com/sdk/docs/install"
        )
    env = {**os.environ, "CLOUDSDK_CORE_DISABLE_PROMPTS": "1"}
    done = subprocess.run(
        [program, *args], check=False, stdin=subprocess.DEVNULL, capture_output=True, text=True, env=env
    )
    if done.returncode != 0:
        raise failure(done.stderr)
    return done.stdout


def vm(fields):
    return [fields["instance"], f"--project={fields['project']}", f"--zone={fields['zone']}"]


def yes(fields, name):
    return fields.get(name, "").lower() in ("yes", "true", "1")


def last(url):
    return url.rsplit("/", 1)[-1]


def status(fields):
    # Not `instances list`: it answers a failed request with an empty list and exit code 0
    said = json.loads(gcloud("compute", "instances", "describe", *vm(fields), "--format=json"))
    if said["status"] in ("SUSPENDED", "SUSPENDING"):
        raise Failure(
            "config",
            f"the VM is {said['status'].lower()}: `gcloud compute instances resume` it, then stop it if you like",
        )
    state = STATES.get(said["status"], "unknown")
    answer = {"state": state}
    if state == "running":
        network = said["networkInterfaces"][0]
        if yes(fields, "internal_ip"):
            answer["address"] = network["networkIP"]
        else:
            answer["address"] = next((a["natIP"] for a in network.get("accessConfigs", []) if a.get("natIP")), None)
            if answer["address"] is None:
                raise Failure(
                    "config",
                    "the VM has no external address: give it one, or set internal_ip=yes if you reach its network",
                )
        if said.get("lastStartTimestamp"):
            answer["since"] = datetime.fromisoformat(said["lastStartTimestamp"]).timestamp()
    gpus = [f"{g['acceleratorCount']} x {last(g['acceleratorType'])}" for g in said.get("guestAccelerators", [])]
    # A Local SSD (SCRATCH) is not billed while the VM is stopped
    kept = sum(int(d.get("diskSizeGb", 0)) for d in said.get("disks", []) if d.get("type") != "SCRATCH")
    answer["details"] = {
        "type": last(said["machineType"]),
        "gpu": ", ".join(gpus) or "none",
        "zone": last(said["zone"]),
        "spot": "yes" if said.get("scheduling", {}).get("provisioningModel") == "SPOT" else "no",
        "disks": f"{kept} GB, billed also while it is stopped",
    }
    return answer


def answer_for(machine):
    try:
        return machine["id"], status(machine["fields"])
    except Failure as e:
        return machine["id"], {"error": {"code": e.code, "message": str(e)}}


def switch(verb, fields):
    """Start or stop; both wait for the operation, whose error tells of a zone without a free machine."""
    # Without the flag gcloud refuses to stop a VM with a Local SSD, also when it stops for being idle
    discard = ["--discard-local-ssd=true"] if verb == "stop" and yes(fields, "discard_local_ssd") else []
    try:
        gcloud("compute", "instances", {"start": "start", "stop": "stop"}[verb], *vm(fields), *discard, "--format=json")
    except Failure as e:
        if "discard-local-ssd" in str(e):
            # The fields of a host do not change while its machine runs, so this one stop is the user's
            hint = (
                "the VM has a Local SSD, which a stop wipes. Stop it this once with `gcloud compute instances stop "
                f"{' '.join(vm(fields))} --discard-local-ssd=true`, then allow it for the next stops with "
                "`expmgr host set ALIAS --set discard_local_ssd=yes`"
            )
            raise Failure("config", hint) from e
        raise


def main():
    verb, request = sys.argv[1], json.load(sys.stdin)
    if verb == "status":
        with ThreadPoolExecutor(8) as pool:
            print(json.dumps({"machines": dict(pool.map(answer_for, request["machines"]))}))
        return 0
    try:
        switch(verb, request["machine"]["fields"])
    except Failure as e:
        print(json.dumps({"error": {"code": e.code, "message": str(e)}}))
        return 1
    print(json.dumps({"ok": True}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

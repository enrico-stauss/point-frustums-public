"""Starts and stops VMs of Example Cloud for expmgr, through the user's own `cloudctl` and its login.

Called as `cloud.py status|start|stop`: one JSON object on stdin, one on stdout, anything else on stderr.
"""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

# The provider's words for a state. One that is not here is "unknown", never "stopped"
STATES = {"RUNNING": "running", "BOOTING": "starting", "HALTING": "stopping", "OFF": "stopped"}
# Words of the provider's errors, and the code that expmgr decides by
CODES = {
    "not logged in": "auth",
    "permission": "auth",
    "quota": "quota",
    "no capacity": "capacity",
    "not found": "config",
}


class Failure(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def cloudctl(verb, fields):
    region = ["--region", fields["region"]] if fields.get("region") else []
    try:
        # A list, no shell. No stdin: a question of the tool must fail, as nobody can answer it
        done = subprocess.run(
            ["cloudctl", verb, fields["vm"], *region, "--json"],
            check=False,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        raise Failure("config", "cloudctl is not on the PATH of the user that runs the expmgr server") from None
    if done.returncode != 0:
        said = done.stderr.strip() or f"cloudctl {verb} failed without a message"
        # The end of a long message: tools print their warnings first and the error last
        raise Failure(next((code for words, code in CODES.items() if words in said.lower()), "other"), said[-400:])
    return done.stdout


def status(fields):
    vm = json.loads(cloudctl("describe", fields))
    answer = {"state": STATES.get(vm["status"], "unknown"), "details": {"type": vm["type"], "gpu": vm["gpu"]}}
    if answer["state"] == "running":
        answer["address"] = vm["public_ip"]
        answer["since"] = vm["started_ms"] / 1000  # unix seconds
    return answer


def attempt(do, fields):
    """Its answer, or the error of this one machine: the others are answered all the same."""
    try:
        return do(fields)
    except Failure as e:
        return {"error": {"code": e.code, "message": str(e)}}
    except Exception as e:
        return {"error": {"code": "other", "message": f"{type(e).__name__}: {e}"}}


def main():
    verb, request = sys.argv[1], json.load(sys.stdin)
    if verb == "status":
        with ThreadPoolExecutor(8) as pool:
            said = pool.map(lambda m: (m["id"], attempt(status, m["fields"])), request["machines"])
            answer = {"machines": dict(said)}
    else:

        def change(fields):
            cloudctl(verb, fields)
            return {"ok": True}

        answer = attempt(change, request["machine"]["fields"])
    print(json.dumps(answer))


if __name__ == "__main__":
    main()

"""
A provider of tests/plugins.rs: machines in the JSON file `world` beside it, by the host's field `vm`:
{"vms": {vm: {"state", "since"}}}. Each call is a line of `calls`. A file beside it changes what it does:
`garbage` (answers no JSON), `expired` (the state is
refused), `capacity` (a start is refused, once per line of the file), `signed-out` (a start is
refused), `slow` (a start leaves the
machine `starting` while the file exists).
"""

import json
import os
import sys
import time
from pathlib import Path

# The test's own directory: the plugin runs from the server's copy
home = Path(Path(__file__).with_name("home").read_text().strip())


def path(name):
    return home / name


def main():
    verb, request = sys.argv[1], json.load(sys.stdin)
    with open(path("calls"), "a") as f:
        f.write(verb + "\n")
    if path("garbage").exists():
        print("Segmentation fault")
        return
    world = json.loads(path("world").read_text())
    if verb == "status":
        said = {}
        for m in request["machines"]:
            vm = world["vms"].get(m["fields"]["vm"])
            if vm is None:
                said[m["id"]] = {"error": {"code": "config", "message": f"no VM {m['fields']['vm']}"}}
                continue
            if path("expired").exists():
                said[m["id"]] = {"error": {"code": "auth", "message": "sign in again"}}
                continue
            if vm["state"] == "starting" and not path("slow").exists():
                vm.update(state="running", since=time.time())
                write(world)
            said[m["id"]] = {"state": vm["state"], "since": vm.get("since"), "details": {"type": "fake-1"}}
        print(json.dumps({"machines": said}))
        return
    vm = world["vms"][request["machine"]["fields"]["vm"]]
    if verb == "start":
        refusals = path("capacity").read_text().splitlines() if path("capacity").exists() else []
        if refusals:
            path("capacity").write_text("\n".join(refusals[1:]))
            print(json.dumps({"error": {"code": "capacity", "message": "the zone is full"}}))
            sys.exit(1)
        if path("signed-out").exists():
            print(json.dumps({"error": {"code": "auth", "message": "sign in again"}}))
            sys.exit(1)
        vm["state"] = "starting"
    else:
        vm["state"] = "stopped"
    write(world)
    print(json.dumps({"ok": True}))


def write(world):
    with open(path("world.new"), "w") as f:
        json.dump(world, f)
    os.replace(path("world.new"), path("world"))


main()

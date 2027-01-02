---
name: expmgr-plugin
description: Write, test and install a plugin with which expmgr starts and stops the machines of a provider (a cloud, a GPU rental, a hypervisor, a smart plug). Use it when asked to let expmgr use, start or stop machines of X, or to change or repair a folder with a plugin.toml.
---
# Let expmgr start and stop machines of a provider

expmgr runs trainings on **hosts**, which it reaches over ssh. A **plugin** is a folder that lets it switch on and off the
machine behind a host. It needs no build and no restart of the server. You need nothing of expmgr's source: this page is
the whole contract, and `expmgr plugin test` checks a folder against it.

**The plugin answers three requests**: what is the state of these machines, start this one, stop this one.
**expmgr does the rest, do not build it**: when to start and stop, the idle stop, retries, waiting until the machine runs
and ssh answers, copying code, trainings, checkpoints. A plugin creates and deletes no machine, keeps no state of its own
and never decides to start or stop one.

## Before you write

1. Find out how the user reaches the provider: a CLI that is signed in (best), or an HTTP API. Read its real output, e.g.
   of "describe" for a machine that runs and one that is off. Do not guess field names or words for states.
2. Ask the user for a machine to test with that no one needs now, and whether you may start it: it may cost money.
3. Choose the form. If the provider has one command each to ask, start and stop, and asking can print `running` or
   `stopped`, take **own commands**. Else write a **program**; `{python}` is the server's Python: use only its
   standard library, and nothing newer than 3.9.

## Form 1: own commands

`plugin.toml` in a folder of its own; `{vm}` is the value of the field `vm`:
```toml
name = "power"
protocol = 1

[commands]                                 # lists of words, no shell; each field's value stays one word
status = ["{plugin}/status.sh", "{vm}"]    # prints one word, the state, and the address after it if it is known
start = ["power", "on", "{vm}"]            # exit code 0: the provider took the request
stop = ["power", "off", "{vm}"]

[fields]
vm = { label = "Machine", required = true, help = "its name, as `power list` prints it" }
```
`status` runs once per machine. A failure is an exit code other than 0, with the reason on stderr; to give a code (below),
print the error object as JSON and exit with 1. Scripts need `chmod +x`, or name the interpreter: `["sh", "{plugin}/status.sh", "{vm}"]`.

## Form 2: a program

`command` is run in the plugin's folder with `status`, `start` or `stop` as its last argument, one JSON object on stdin,
and must print exactly one on stdout:
```
status  {"protocol": 1, "machines": [{"id": "gpu1", "fields": {"vm": "a"}}, {"id": "gpu2", "fields": {"vm": "b"}}]}
     -> {"machines": {"gpu1": {"state": "running", "address": "203.0.113.7"}, "gpu2": {"error": {"code": "config", "message": "..."}}}}
start   {"protocol": 1, "machine": {"id": "gpu1", "fields": {"vm": "a"}}}        also stop
     -> {"ok": true}   or   {"error": {"code": "capacity", "message": "no T4 is free in eu-1"}}
```
`status` is asked about once a minute for **all** hosts of the plugin in one call: answer every `id`, each with its own
state or error, all within 60 s. `start` and `stop` may return before it is done; expmgr then asks `status` until it is,
for up to 10 min. A machine still `stopped` 30 s after its start counts as a failed start: say `starting`.

| Key of a state | Meaning |
|---|---|
| `state` | `running`, `stopped`, `starting`, `stopping` or `unknown` |
| `address` | where ssh reaches it now, an IP address or a name, without a user or port. Give it while it runs, if it can change; without it, ssh uses the `HostName` of `~/.ssh/config` |
| `since` | since when it runs, in unix **seconds**. Optional |
| `details` | a flat object of short texts and numbers for the Hosts page: type, GPU, price. Optional, no secrets |

| `code` of an error | For | A training that waits for the machine |
|---|---|---|
| `capacity` | no free machine now | tries again until there is one |
| `auth`, `quota`, `config` | the user has to act: sign in, get a quota, correct a field | fails at once and shows the message |
| `busy`, `other` | anything else, also what you do not recognise | tries 3 times |

## Rules that cost money or runs if broken

- **Never say `stopped` unless the provider said so.** expmgr gives the trainings on a stopped machine up for lost and
  stops watching its bill. A timeout, a failed login, an empty list, an unknown word or a machine that is not found is an
  error or `unknown`. Mind tools that answer a failed request with an empty list and exit code 0.
- **Say `stopped` only when it no longer runs up compute costs.** A machine that is off but still billed for its GPU is
  not stopped; if the provider knows "stop" and "deallocate", use the one that ends the billing.
- **A failed start or stop is an error**, never `{"ok": true}`. Pass the provider's message on, without account names.
- **No secrets** in `plugin.toml`, fields, messages or details: expmgr stores and shows them. Use the login of the
  provider's own tool, or read a key from a file in the home directory of the server's user.
- **Nobody can answer a question**: turn off prompts, and give no stdin to the tools you call.
- **No shell strings**: pass fields as separate arguments. The server may run as a service with a short `PATH`: if the
  tool is installed elsewhere, look there too, and say so with `config` if it is missing.

## Each field needs a help text

`[fields]` is the form that the user fills in when they add a host. `label` and `help` are required: `help` says what to
enter and where to find it, for someone who has not read the plugin. Mark what it cannot work without as `required = true`.
All values are texts; one that is not given is missing in a program's `fields`, and empty in a command.

## Example: the folder `cloud`, for a provider with a CLI

`cloud/plugin.toml`:
```toml
name = "cloud"                       # what `--provider` names; lower-case letters, digits, - and _
version = "1"
protocol = 1
command = ["{python}", "{plugin}/cloud.py"]

[machine]                            # leave a key out if you are not sure: these are the careful defaults
disk = "persistent"                  # "ephemeral": a stop wipes the disk
guest_shutdown_ends_billing = false  # true only if `sudo shutdown` inside the machine ends its billing

[fields]                             # what the user gives for each host
vm = { label = "VM", required = true, help = "its name, as in `cloudctl list`" }
region = { label = "Region", help = "e.g. eu-1; empty: the one `cloudctl` is set to" }
```
`cloud/cloud.py`:
```python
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
```

## Test it

```sh
expmgr plugin test ./cloud --set vm=trainer-1               # asks for its state; starts nothing, needs no server
expmgr plugin test ./cloud --set vm=trainer-1 --start-stop  # starts and stops it for real: only with the user's consent
```
Each line is `ok`, `note` or `FAIL` with what to change; the exit code is 1 after a `FAIL`. Repeat until there is none.
It also asks for machines that do not exist, with one required field wrong at a time; each must be an error. Then check what it cannot know: that the state
and the address are those the provider shows, and what you answer while signed out.

## Install it

On the machine of the expmgr server, in its repository, as the user that runs it; the running server takes it at once:
```sh
expmgr plugin add ./cloud          # a copy: after each change of the folder `expmgr plugin update ./cloud`
expmgr host add gpu1 --workdir /data/expmgr --provider cloud --set vm=trainer-1 --idle-shutdown-min 20
expmgr host start gpu1 && expmgr host check gpu1
expmgr host stop gpu1
```
Ask the user before `plugin add`: it runs with their rights and can spend their money. `gpu1` has to be a `Host` in that
user's `~/.ssh/config`, with `User` and `IdentityFile`; any `HostName` will do if the plugin gives the address. The workdir
is an absolute path on a disk of the machine. Without `--idle-shutdown-min` nothing stops an idle machine.
`expmgr plugin check cloud` asks for the state of all hosts of an installed plugin.

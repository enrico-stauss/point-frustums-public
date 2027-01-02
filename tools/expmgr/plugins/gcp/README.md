# GCP plugin for expmgr

Starts and stops Google Compute Engine VMs behind expmgr's hosts, and tells expmgr their address, which changes at each start.
What plugins are: "Machines of a provider" in [expmgr's README](../../README.md).

## Setup

1. Install the [gcloud CLI](https://cloud.google.com/sdk/docs/install) for the user the server runs as, and sign in:
   `gcloud auth login`. The account may start, stop and get instances (the role Compute Instance Admin has all three).
2. Create the VM yourself, with a GPU driver, `git`, `python3`, `rsync` and `uv`, and your ssh key. The plugin creates and
   deletes nothing.
3. An entry for it in `~/.ssh/config`. Its address is replaced, so any will do:

   ```
   Host vm1
       # address: from the plugin
       HostName 192.0.2.1
       User <USERNAME_ON_THE_VM>
       IdentityFile ~/.ssh/gcp
       IdentitiesOnly yes
       StrictHostKeyChecking accept-new
   ```
4. Install the plugin and add the host:

   ```sh
   expmgr plugin add tools/expmgr/plugins/gcp
   expmgr host add vm1 --workdir /home/me/expmgr --gpus 1 --provider gcp \
     --set project=my-project --set zone=europe-west4-a --set instance=vm1
   expmgr plugin check gcp         # asks Google, starts nothing
   expmgr host start vm1           # billed from here on
   expmgr host set vm1 --idle-shutdown-min 15
   ```

`--set internal_ip=yes` reaches the VM by its internal address (a VPN).

## What to know

- **A stopped VM still costs** its disks and a reserved address. Delete it with `gcloud` when you no longer need it.
- **Spot VMs**: one that Google takes away is started again for runs with `restart_policy=restart-from-checkpoint`. Create it
  with `--instance-termination-action=STOP`; with `DELETE` the VM and its disk are gone.
- **No free GPU**: a zone can be out of them for hours. A recovery tries on, `host start` says so. A VM cannot change its zone.
- **Quota**: `GPUS_ALL_REGIONS` is often 1 in a new project: then a second VM with a GPU does not start, whatever its region.
- A suspended VM is an error, as it must be resumed and not started.
- **Local SSD**: a stop wipes it, so Google refuses to stop the VM, also when it is idle, until you allow that with
  `expmgr host set vm1 --set discard_local_ssd=yes`, while the VM is stopped. It suits what can be had again: mount it at each boot before ssh
  starts, with the workdir's `experiments` and `cache` on it, and keep the rest of the workdir (environments, builds) on
  the boot disk. Checkpoints that were not pulled are lost with it: use `restart_policy=restart-from-checkpoint`.

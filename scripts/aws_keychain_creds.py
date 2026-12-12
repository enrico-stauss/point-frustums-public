#!/usr/bin/env python3
"""
An AWS credential_process that reads an access key from the macOS Keychain, so that no secret is stored in a file.

Store the key once (the access key id as the account, the secret is prompted for and never in the shell history):

    security add-generic-password -s pf-r2-rw -a <access_key_id> -w

and select it in ~/.aws/config (no secret there either):

    [profile pf-r2-rw]
    credential_process = python3 /path/to/scripts/aws_keychain_creds.py pf-r2-rw
    endpoint_url = https://<account_id>.r2.cloudflarestorage.com
    region = auto

Then: AWS_PROFILE=pf-r2-rw python -m point_frustums.utils.stream_sync ...
"""

import json
import re
import subprocess
import sys


def find_password(service: str, *args: str) -> str:
    # The error of a failed call names the command only, never the output
    return subprocess.run(
        ["security", "find-generic-password", "-s", service, *args], capture_output=True, text=True, check=True
    ).stdout


def main(service: str) -> None:
    account = re.search(r'"acct"<blob>="([^"]*)"', find_password(service))
    if account is None:
        sys.exit(f"The Keychain item {service} has no account (the access key id)")
    secret = find_password(service, "-w").rstrip("\n")
    print(json.dumps({"Version": 1, "AccessKeyId": account.group(1), "SecretAccessKey": secret}))


if __name__ == "__main__":
    main(sys.argv[1])

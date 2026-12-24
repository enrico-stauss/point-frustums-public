---
type: process
universe: live
status: verified
description: Set up the macOS Keychain item (expmgr-r2-mint) so expmgr mints scoped read-only R2 credentials for remote trainings and for local jobs on their data
verified: 2026-12-22 @ 892236e
consumes: [../objects/tooling/expmgr.md]
produces: []
---

# setup-r2-mint

One-time setup on the Mac so `expmgr` mints short-lived (6 h), prefix-scoped, `object-read-only` R2 credentials for remote hosts (`tools/expmgr/src/r2.rs::Minter`).

## Input → Movement → Output

Input: a Cloudflare account with an R2 bucket holding the training stream. Movement: create a read-only parent R2 token and an Account API token that can mint temporary credentials, then store the account ID, parent Access Key ID, and minting token in the macOS Keychain. Output: Keychain item `expmgr-r2-mint`, read per prepare with no server restart needed.

## Why two tokens

Cloudflare's `POST /accounts/{account_id}/r2/temp-access-credentials` separates API authentication from the S3 permission ceiling:

- **Minting API token** (`Authorization: Bearer …`): proves the Mac may ask Cloudflare to mint temporary credentials.
- **Parent R2 token** (`parentAccessKeyId` in the request body): caps what the minted credentials can do (they can never exceed the parent's permissions) and acts as the revocation anchor (revoking the parent immediately invalidates all minted credentials). `expmgr` only stores its **Access Key ID**, never its Secret Access Key.

## Steps

1. **Find your Cloudflare Account ID.** It is the hex ID in the dashboard URL (`dash.cloudflare.com/<account_id>/…`), under **R2 → Overview → Account details**, or the subdomain of `endpoint_url` in `~/.aws/config` (`https://<account_id>.r2.cloudflarestorage.com`).
2. **Get a parent R2 Access Key ID.** In the Cloudflare dashboard under **R2 → Manage R2 API Tokens**, create (or reuse) an **Account API Token** (preferred over a User token so it is tied to the account, though either works on a personal account) with **Object Read** scoped to the stream's bucket. Note its **Access Key ID** (`<parent_access_key_id>`).
3. **Create the Cloudflare minting API token.** Under **Manage Account → Account API Tokens → Create Token** (again, **Account API Token** preferred):
   - Do **not** pick the *"Create additional tokens"* template (that manages general Cloudflare API tokens, not R2 temporary credentials).
   - Click **Start from scratch (Custom)** → **Start with an Account policy**.
   - Add **Workers R2 Storage → Edit** scoped to your account (verified 2026-12-22 against `temp-access-credentials`).
   - Create the token and copy its value.
4. **Store in macOS Keychain** (never puts the token in shell history):
   ```sh
   security add-generic-password -s expmgr-r2-mint -a <account_id>:<parent_access_key_id> -w
   ```
   At the `password data for new item` prompt, paste the **Cloudflare minting API token from step 3** (and confirm). Pass `-U` if updating an existing item.
5. **Verify.** Confirm `security find-generic-password -s expmgr-r2-mint` succeeds, or check the next remote run's `build.log` for `R2: read-only credentials for s3://…` (`expmgr` reads the Keychain per prepare; no server restart is needed).

## If you change this

- **Hits:** remote trainings reading `s3://` stream roots (`tools/expmgr/src/r2.rs::KEYCHAIN_SERVICE`, `tools/expmgr/src/executor/ssh_host/credentials.rs::provide_credentials`), and local renders and ledgers of such runs without a local copy of the same data (`tools/expmgr/src/jobs/stream.rs::provide_stream`).
- **Does not hit:** local trainings or hosts without the Keychain item (which fall back to the host's own AWS configuration).

## Surfaces

| Surface | Role |
|---|---|
| user | creates the two tokens in Cloudflare and runs `security add-generic-password` |
| expmgr | reads `expmgr-r2-mint` per prepare and renews scopes at half-life |

## See

- Objects: [expmgr](../objects/tooling/expmgr.md)
- Source: `tools/expmgr/src/r2.rs`, `tools/expmgr/README.md` (R2 credentials for a host's stream)

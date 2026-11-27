# Installation

## Requirements

- Linux on x86_64 or arm64 for both orbit-server and orbit-worker.
- PostgreSQL 14 or newer for orbit-server. SQLite is not supported for the server
  (support was removed in 2.2.0).
- Outbound HTTPS from every worker to the server's API address.

## Installing the server

Download the release archive for your platform, unpack it and put the binaries on your
`PATH`. A container image is also published as `orbit/server:2.4`.

1. Create a database and a user for Orbit in PostgreSQL.
2. Write a configuration file, usually `/etc/orbit/orbit.toml` (see Configuration).
3. Create the schema with `orbitctl init --config /etc/orbit/orbit.toml`. The command is
   safe to run more than once; it only applies migrations that are missing.
4. Start the server with `orbit-server --config /etc/orbit/orbit.toml`.

Check that it is up with `curl http://localhost:7420/healthz`, which returns
`{"status": "ok"}`.

## Adding workers

Workers join the cluster with a join token.

1. On a machine with admin access, run `orbitctl token create --role worker`. The token
   is printed once; store it somewhere safe. Join tokens expire after 24 hours unless you
   pass `--ttl` with a different duration.
2. On the worker machine, start the agent:

   ```
   orbit-worker --server https://orbit.example.internal:7420 \
     --token <join-token> --queues default,reports
   ```

3. The worker exchanges the join token for its own long-lived credential, stored in
   `/var/lib/orbit-worker/credential`. The join token is not needed after the first start.

Run `orbitctl workers list` to confirm the worker is registered and shows as `ready`.

## Upgrading

Upgrade servers first, then workers. A worker can talk to a server up to one minor
version newer than itself (a 2.3 worker works with a 2.4 server), but not the other way
around. Run `orbitctl init` after upgrading the server binary to apply new migrations.

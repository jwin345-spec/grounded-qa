# orbitctl reference

`orbitctl` talks to the orbit-server API. It reads the server address from
`ORBIT_ADDR` and an API token from `ORBIT_TOKEN`.

## Jobs

| Command | Description |
| ------- | ----------- |
| `orbitctl jobs create -f job.toml` | Create a job, or update it if a job with that name exists. |
| `orbitctl jobs list` | List jobs with their next scheduled time. |
| `orbitctl jobs pause <name>` | Stop scheduling new runs. Runs in progress keep going. |
| `orbitctl jobs resume <name>` | Resume a paused job. Missed runs follow the job's misfire policy. |
| `orbitctl jobs trigger <name>` | Start a run now, outside the schedule. |
| `orbitctl jobs delete <name>` | Delete a job. Its run history is kept for 30 days. |

## Runs

| Command | Description |
| ------- | ----------- |
| `orbitctl runs list [--state STATE] [--job NAME]` | List recent runs. |
| `orbitctl runs logs <run-id> [--follow]` | Print a run's output; `--follow` streams it while the run is active. |
| `orbitctl runs cancel <run-id>` | Cancel a pending or running run. A running process gets `SIGTERM`. |
| `orbitctl runs retry <run-id>` | Start a failed run again with a fresh attempt count. |

## Workers

| Command | Description |
| ------- | ----------- |
| `orbitctl workers list` | List workers, their queues, free slots and last heartbeat. |
| `orbitctl workers drain <worker-id>` | Stop giving the worker new runs; runs in progress finish normally (added in 2.4.0). |

## Administration

| Command | Description |
| ------- | ----------- |
| `orbitctl init --config FILE` | Create or migrate the database schema. |
| `orbitctl token create --role worker` | Create a worker join token (expires after 24 hours by default). |
| `orbitctl secret set <name>` | Store a secret read from standard input. |
| `orbitctl doctor` | Check server health, database connectivity, clock skew and worker heartbeats. |

## Exit codes

`orbitctl` exits with 0 on success, 1 when the server reports an error and 3 when it
cannot reach the server.

# Queues and concurrency

## Worker slots

Each worker runs a limited number of runs at the same time, set with its `concurrency`
option (`orbit-worker --concurrency 8`). The default is 4 slots per worker. A worker only
asks the server for new work when it has a free slot.

## Overlapping runs of the same job

If a job is still running when its next scheduled time arrives, the job's `overlap`
policy decides what happens:

- `skip` (default): the new run is not created. The skipped time is recorded in the job's
  history as `skipped_overlap`.
- `queue`: the new run waits in `pending` until the previous one finishes.
- `allow`: both run at the same time, up to `max_concurrent_runs` (default 1, which makes
  `allow` behave like `skip`; raise it to permit real overlap).

## Priorities

Runs in a queue are ordered by priority, from 0 to 9. Higher numbers run first; runs with
the same priority run in the order they were created. The default priority is 5. Set it
per job:

```toml
priority = 8
```

Priority only orders runs inside one queue. It does not let a run jump to a worker that
is not subscribed to its queue.

## Rate limits

A queue can limit how many runs start per time window:

```toml
[queues.reports]
rate_limit = "100/m"
```

Runs that would exceed the limit stay `pending` until the window allows them. Rate limits
are enforced by the active scheduler, so they hold across all workers.

## Leases and lost workers

A worker holds a lease on every run it executes and renews it with a heartbeat every 10
seconds. If the server does not hear from the worker for 45 seconds, the lease expires.
The run is marked as lost and, if it has attempts left, it is queued again for another
worker. This means a command can occasionally run twice (for example after a network
partition), so jobs should be safe to repeat.

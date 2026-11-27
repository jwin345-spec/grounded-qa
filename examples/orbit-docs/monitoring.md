# Monitoring

## Metrics

orbit-server exposes Prometheus metrics on a separate port, 7421 by default (see
`metrics_listen` in Configuration). The most useful ones are:

- `orbit_runs_total{job, state}`: counter of finished runs by final state.
- `orbit_run_duration_seconds{job}`: histogram of run durations.
- `orbit_queue_depth{queue}`: number of `pending` runs per queue.
- `orbit_schedule_lag_seconds`: how late the scheduler started runs, compared with their
  scheduled time.
- `orbit_workers_ready`: number of workers with a recent heartbeat.

Workers do not expose metrics of their own; everything is reported through the server.

## Suggested alerts

- `orbit_queue_depth` growing for more than 10 minutes usually means there are not enough
  worker slots for that queue.
- `orbit_schedule_lag_seconds` above 60 means the scheduler is falling behind; check the
  database and the active server's CPU.
- A rising rate of `orbit_runs_total{state="timed_out"}` for one job often means its
  timeout is too short for its current workload.

## Logs

Server and worker logs are written to standard output as JSON lines by default. Every
line about a run includes `run_id` and `job` fields, so logs from the server and the
worker that executed the run can be joined. The command's own output is stored separately
and read with `orbitctl runs logs`. Run output is kept for 14 days.

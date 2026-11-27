# Retries and timeouts

## Retry policy

When a run fails, Orbit can start it again. The number of attempts is set with
`max_attempts`, which counts the first attempt too. The default is 3, so a job that keeps
failing runs three times in total before Orbit gives up.

```toml
[retry]
max_attempts = 5
backoff = "exponential"
initial_delay = "10s"
max_delay = "10m"
```

### Backoff

With the default exponential backoff, the delay before the second attempt is
`initial_delay` (10 seconds by default), and each later delay is twice the previous one,
capped at `max_delay` (10 minutes by default). Orbit adds random jitter of up to 20% in
either direction so that many jobs failing at once do not all retry at the same moment.
Set `backoff = "fixed"` to wait `initial_delay` between every attempt instead.

### What counts as a failure

By default a run is retried when the command exits with a non-zero code or hits its
timeout. Exit codes listed in `no_retry_exit_codes` are treated as permanent failures and
are not retried. Use this for errors such as invalid input, where trying again cannot
help:

```toml
[retry]
no_retry_exit_codes = [2, 64]
```

Exit code 75 (`EX_TEMPFAIL`) is reserved for temporary failures and cannot be listed in
`no_retry_exit_codes`.

### After the last attempt

When the final attempt fails, the run moves to the `failed` state and stays there. Failed
runs can be listed with `orbitctl runs list --state failed` and started again by hand with
`orbitctl runs retry <run-id>`, which creates a new run with a fresh attempt count.

## Timeouts

Every run has a time limit, set with `timeout` on the job. The default is one hour.

```toml
timeout = "30m"
```

When a run reaches its timeout, the worker sends `SIGTERM` to the process. If the process
is still running 30 seconds later, the worker sends `SIGKILL`. The run's state becomes
`timed_out`, and it is retried if attempts remain.

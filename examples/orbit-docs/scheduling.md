# Scheduling

Every job has exactly one schedule. Orbit supports three kinds.

## Cron expressions

Cron schedules use the standard five fields: minute, hour, day of month, month and day of
week. A seconds field is not supported.

```toml
[schedule]
cron = "30 2 * * 1-5"   # 02:30 on weekdays
```

Orbit also accepts the shortcuts `@hourly`, `@daily`, `@weekly` and `@monthly`.

## Intervals

Interval schedules run a job repeatedly with a fixed gap, written as a duration such as
`"15m"`, `"2h"` or `"1d"`.

```toml
[schedule]
every = "15m"
```

The minimum interval is one minute. (Before 2.3.0 the minimum was five minutes.) The gap
is measured between scheduled start times, not from when the previous run finished, so a
slow run does not push later runs back.

## One-off runs

A job can run exactly once at a given moment, written as an RFC 3339 timestamp:

```toml
[schedule]
at = "2026-03-01T09:00:00+01:00"
```

After a one-off job has run it is marked `completed` and is not scheduled again.

## Time zones

Schedules are evaluated in UTC unless the job sets a time zone:

```toml
[schedule]
cron = "0 8 * * *"
timezone = "Europe/Berlin"
```

Time zones use IANA names. When a daylight saving change skips an hour, a run that would
have fallen inside the missing hour starts at the next valid time. When an hour repeats,
the run happens once, in the first occurrence of that hour.

## Missed runs

A run is *missed* when the scheduler could not start it on time, for example because all
servers were down. What happens next is controlled by the job's `misfire` policy:

| Policy     | Behaviour                                                    |
| ---------- | ------------------------------------------------------------ |
| `skip`     | Missed runs are dropped; the job waits for its next time.    |
| `run_once` | One run starts as soon as possible, however many were missed. This is the default. |
| `run_all`  | Every missed run is started, oldest first (added in 2.4.0).  |

A run that is late by less than `misfire_grace` (default 300 seconds) is not treated as
missed; it simply starts late.

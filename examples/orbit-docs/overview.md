# Orbit overview

Orbit is a self-hosted job scheduler for running recurring and one-off tasks on a pool of
workers. You describe a job once (what to run, when, and where), and Orbit takes care of
starting it on time, retrying it when it fails and keeping a history of every run.

## Components

An Orbit installation has three parts:

- **orbit-server** runs the scheduler and the HTTP API. It stores all state (jobs,
  schedules, runs and log metadata) in PostgreSQL. The API listens on port 7420 by
  default.
- **orbit-worker** is a small agent installed on every machine that executes jobs. Workers
  pull work from the server; the server never opens connections to workers.
- **orbitctl** is the command line client used by operators and in CI pipelines.

You can run more than one orbit-server for availability. Only one of them is the active
scheduler at any time; the others serve API requests and take over scheduling within a
few seconds if the active one stops. Leadership is coordinated through a PostgreSQL
advisory lock, so no extra coordination service is needed.

## Core concepts

- **Job**: a named definition containing the command, its schedule, the queue it runs on
  and its retry and timeout settings. Jobs are written in TOML.
- **Run**: one execution of a job. Each run has a state: `pending`, `running`,
  `succeeded`, `failed`, `cancelled` or `timed_out`.
- **Queue**: a named stream of runs. Workers subscribe to one or more queues. A job that
  does not name a queue uses the `default` queue.
- **Schedule**: when a job runs. Orbit supports cron expressions, fixed intervals and
  one-off timestamps (see Scheduling).

## What Orbit is not

Orbit runs commands; it is not a workflow engine. It has no built-in notion of
dependencies between jobs. If job B must run after job A, have job A call
`orbitctl jobs trigger B` as its last step.

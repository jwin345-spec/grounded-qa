# Troubleshooting

Start with `orbitctl doctor`. It checks that the server is healthy, that it can reach the
database, that clocks agree and that workers are sending heartbeats.

## A run stays in pending

A run is `pending` until a worker picks it up. If it stays there:

- Check that at least one worker is subscribed to the run's queue with
  `orbitctl workers list`. A typo in the queue name is the most common cause.
- Check whether all slots on those workers are busy. `orbit_queue_depth` rising while
  workers show zero free slots means you need more workers or more concurrency.
- Check whether the queue has a `rate_limit` that is holding runs back.
- If the job uses `overlap = "queue"`, a long previous run blocks the next one.

## "lease expired" errors

The server gave up on a worker because it missed heartbeats for 45 seconds. Typical
causes are a worker machine that is overloaded, a network problem between worker and
server, or a worker that was stopped without being drained. Use
`orbitctl workers drain <worker-id>` before maintenance so runs are not lost.

## Clock skew warnings

Orbit warns when a worker's clock differs from the server's by more than 2 seconds.
Large skew makes lease expiry unreliable. Run NTP (or chrony) on every machine.

## A cron job did not run at the expected time

- Remember that schedules are in UTC unless the job sets `timezone`.
- Check the job is not paused (`orbitctl jobs list` shows paused jobs).
- If the servers were down at that moment, the `misfire` policy decides whether the run
  happens later. With `skip`, it does not.

## Worker cannot join

`orbit-worker` exits with "token expired" when the join token is older than its TTL (24
hours by default). Create a new token with `orbitctl token create --role worker`.

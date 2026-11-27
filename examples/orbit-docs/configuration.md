# Configuration

orbit-server reads a TOML file passed with `--config`. Every setting can also be set with
an environment variable: take the section and key, join them with an underscore, upper-case
them and add the `ORBIT_` prefix. For example `[database] url` becomes
`ORBIT_DATABASE_URL`. Environment variables override the file.

## Example

```toml
[server]
listen = "0.0.0.0:7420"
metrics_listen = "0.0.0.0:7421"

[database]
url = "postgres://orbit@db.internal:5432/orbit"
pool_size = 10

[scheduler]
tick_interval = "1s"

[log]
level = "info"
format = "json"
```

## Sections

### server

- `listen`: address for the HTTP API. Default `0.0.0.0:7420`.
- `metrics_listen`: address for the Prometheus metrics endpoint. Default `0.0.0.0:7421`.
- `tls_cert` and `tls_key`: paths to a certificate and key. When both are set the API is
  served over HTTPS.

### database

- `url`: PostgreSQL connection URL. Required.
- `pool_size`: maximum number of database connections per server. Default 10.

### scheduler

- `tick_interval`: how often the active scheduler looks for runs that are due. Default
  one second. Lower values do not make cron schedules more precise than one minute.

### log

- `level`: `debug`, `info`, `warn` or `error`. Default `info`.
- `format`: `json` or `text`. Default `json`.

## Secrets

Job definitions should not contain passwords or tokens. Store them in Orbit instead:

```
orbitctl secret set warehouse-password
```

The command reads the value from standard input. Reference it from a job's environment
as `secret://warehouse-password`. Secrets are encrypted at rest with the key given in
`ORBIT_SECRET_KEY`, and they are resolved on the worker just before the command starts,
so they never appear in the job definition or in run history.

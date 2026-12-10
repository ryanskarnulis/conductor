# Backups

Conductor's database is one SQLite file, `data/conductor.db` (`/data` in the
container): the timeline, the ledger of what the apps did, saved facts and
memory. A `litestream` sidecar in `docker-compose.yml` replicates it
continuously (#292), configured by `litestream.yml`. This is the stopgap until
the database moves to the shared Postgres server (#291), whose backups then
replace it.

Litestream streams the write-ahead log to a replica as writes land, so the
database can be restored to any point in time. The app runs SQLite in WAL mode
(`backend/app/db/session.py`), which Litestream requires.

## Replica target

By default the sidecar writes a file replica to `data/replica/` (gitignored
with the rest of `data/`). That covers a broken migration, app-level
corruption or a mistaken delete, but **not losing the disk**: the replica
shares the mount. For off-host durability, repoint the replica `path` in
`litestream.yml` at an NFS / second-disk mount, or uncomment its S3 block and
set `LITESTREAM_S3_*` in `.env`.

## Restore

Restore uses the same config and writes a scratch file to inspect before it
goes live:

```bash
docker compose run --rm --no-deps litestream \
  restore -config /etc/litestream.yml -o /data/restored.db /data/conductor.db
# Go live: stop the backend, replace data/conductor.db with the restored
# copy (remove the old conductor.db-wal and -shm beside it), start again.
```

The restore drill (a turn written after the sidecar's first snapshot shows
up in a restore, and every table's row count matches the live database) has
not been run yet; run it on the deployed stack and record it here.

## Without Docker (`./main.sh`)

Litestream also runs as a plain host binary against the same `litestream.yml`
with `path` pointed at your real `data/conductor.db`, under systemd so it
restarts with the box:

```ini
# /etc/systemd/system/litestream-conductor.service
[Service]
ExecStart=/usr/local/bin/litestream replicate -config /path/to/litestream.yml
Restart=always
```

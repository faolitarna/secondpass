# Stop on a stale file, and never rebuild it

Each index and Run has a record of the settings and inputs that made it. When
the record does not match the current ones, `retrieve`, `rerank` and
`evaluate` stop and name the file to delete. They do not rebuild it. A rebuild
can take minutes or cost money, so it must be a conscious step. The owner:
"stoping is the way to go, rebuildin g should be concious command"
(2026-12-13).

## Consequences

A code change that changes no recorded value does not make a file stale. To
redo the work, delete the file by hand.

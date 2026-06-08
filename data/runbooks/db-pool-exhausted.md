# Runbook: Database Connection Pool Exhausted

## Error signature
`error=PoolExhausted`, log message "db connection pool exhausted".

## Likely cause
All connections in the pool are checked out and not returned. Usually caused by slow
queries holding connections, a leak (connections not closed), or a traffic spike that
exceeds pool size.

## Remediation steps
1. Identify long-running queries holding connections.
2. Kill obviously stuck queries if safe.
3. Increase the connection pool size as a short-term mitigation if the DB has headroom.
4. Look for a recent deploy that may have introduced a connection leak; roll back if found.

## Risk / approval
Increasing pool size affects the shared database. Coordinate with the DBA before changing.

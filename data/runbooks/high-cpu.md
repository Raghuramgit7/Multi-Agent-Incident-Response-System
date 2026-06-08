# Runbook: High CPU Utilization

## Error signature
`cpu_pct` sustained above 85% with rising `latency_p99_ms`.

## Likely cause
The service is CPU-bound: a traffic spike, an inefficient code path, or insufficient
replicas for current load.

## Remediation steps
1. Confirm whether traffic increased (compare request volume to baseline).
2. Scale out: add replicas / increase the horizontal pod autoscaler max.
3. If traffic is normal, profile for a hot code path introduced by a recent deploy.
4. Consider rolling back the most recent deploy if CPU rose right after it.

## Risk / approval
Scaling out increases cost but is low risk. Rollback is medium risk; notify the team.

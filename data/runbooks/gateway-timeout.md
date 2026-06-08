# Runbook: Payment Gateway Timeout

## Error signature
`error=GatewayTimeout`, log message "payment gateway timeout", latency_p99 at/above 3000ms.

## Likely cause
The upstream payment gateway is slow or unreachable, and our client timeout (3000ms)
is being hit. Often correlates with a spike in `latency_p99_ms` and `error_rate`.

## Remediation steps
1. Check the payment gateway provider status page for an active incident.
2. If the provider is degraded, enable the circuit breaker for the gateway client
   so requests fail fast instead of piling up.
3. Temporarily raise the client timeout only if the provider confirms recovery.
4. Drain and restart the checkout-service pods if connection state is stuck.

## Risk / approval
Restarting checkout-service is customer-impacting. Requires on-call approval before execution.

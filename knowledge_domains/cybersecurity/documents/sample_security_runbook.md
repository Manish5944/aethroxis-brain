# Sample Security Runbook (replace with your own documents)

This is a small sample document for the cybersecurity domain.

## SQL injection (CWE-89)

Mitigation: use parameterized queries and least-privilege database accounts.
Never concatenate untrusted input into SQL strings.

## Cross-site scripting (XSS, CWE-79)

Mitigation: apply contextual output encoding and a strict Content-Security-Policy.
Never insert untrusted input into HTML with innerHTML.

## Cross-site request forgery (CSRF, CWE-352)

Mitigation: use same-site cookies and anti-CSRF tokens on state-changing requests.

## Account security

- Enable multi-factor authentication (MFA) on all admin accounts.
- Rotate API keys and credentials every 90 days or immediately after a suspected breach.
- Track CVEs in your dependency scanner and apply security patches in time.

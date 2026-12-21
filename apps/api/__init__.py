"""
Aethroxis Brain - API Application

FastAPI backend for the Aethroxis Brain system.

Security model:
* Authentication is explicit and reported in /health (`security.auth_mode`):
  per-tenant API keys (`TENANT_API_KEYS`), a single API key
  (`API_SECRET_KEY`), or disabled on loopback only.
* When bound to a non-loopback host, startup is refused unless authentication
  is configured (`REQUIRE_AUTH_NON_LOCAL=true`).
* Conversations, knowledge documents/vectors, user memory, project memory and
  working context are scoped by tenant identity. With `TENANT_API_KEYS` the
  tenant is derived from the authenticated key; a single key accepts an
  optional `X-Tenant-Id` header only when `ALLOW_TENANT_HEADER=true`.

See SECURITY.md and docs/ARCHITECTURE.md for details.
"""

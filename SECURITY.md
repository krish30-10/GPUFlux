# Security policy

GPUFlux is a research prototype and is not a hardened production serving platform.

## Reporting a vulnerability

Please do not publish credentials, tokens, private data, or an exploitable vulnerability in a public issue. Use GitHub's private vulnerability reporting or Security Advisory workflow for this repository when available. If private reporting is unavailable, contact the repository owner privately through GitHub before sharing technical details publicly.

## Sensitive data

- Never commit API keys, access tokens, passwords, private keys, or populated `.env` files.
- Do not commit raw datasets or user/request data unless provenance, permission, and data terms have been reviewed.
- Treat generated logs and experiment outputs as potentially sensitive until inspected.
- Rotate any credential that is accidentally committed; deleting it from the latest tree does not remove it from Git history.

## Deployment warning

The simulator and research controllers are not, by themselves, a secure multi-tenant inference service. Do not expose experimental serving components to untrusted networks without independent authentication, authorization, TLS, rate limiting, and operational review.

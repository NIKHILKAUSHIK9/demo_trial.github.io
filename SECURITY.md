# Security Policy

## Supported versions

| Version | Supported |
|---|---|
| 2.2.x | Yes |
| < 2.2 | No (upgrade to the latest 2.2.x release) |

## Reporting a vulnerability

**Please do not open a public issue for a security problem.**

Use GitHub's private reporting: open the repository's **Security** tab, choose **Report a vulnerability**, and describe what you found. Include the StarNest version (`python -c "import starnest; print(starnest.__version__)"`), how to reproduce it, and the impact you expect. If the Security tab shows no such button, open a normal issue that says only "security contact requested" (no details) and a maintainer will reply with a private channel.

What to expect: an acknowledgement within 7 days, a fix or a written assessment within 30 days for confirmed issues, and credit in the release notes if you want it. StarNest is maintained by a small research team, so these are targets, not guarantees.

## Scope and known design limits

StarNest is research software for analysing Gaia star-cluster data. It is not hardened for hostile networks. In scope: code execution, path traversal, injection, denial of service by a crafted upload, and leaks of one visitor's data to another. Please read the points below before reporting, because they are documented behaviour, not vulnerabilities:

- **No authentication.** The FastAPI back end has no login. Run it with the commands in README section 11 (uvicorn binds to `127.0.0.1` unless you pass `--host`). Do not pass `--host 0.0.0.0` or otherwise expose a local server to an untrusted network.
- **CORS is open** (`allow_origins=['*']`), because the page can be served from the Streamlit wrapper or opened from a file. Another site in your browser can therefore call a StarNest server you started locally. Stop the server when you are not using it.
- **Uploads** are limited by `STARNEST_MAX_UPLOAD_MB` (default 50) and held in server memory in a private per-visitor session (cookie `sn_sid`, `httponly`, `samesite=lax`). Idle sessions are dropped after 6 hours and at most 20 are kept. Do not upload data you are not allowed to share with the host of the server you use. The public app at <https://starnest.streamlit.app/> is intended for public Gaia data only.
- **Outbound requests.** The app contacts public services (IRSA dust maps, the PARSEC/CMD isochrone server, VizieR) when you enable those steps. It sends a cluster name, sky coordinates or isochrone parameters, not your uploaded file.
- **Dependencies** are declared in `pyproject.toml` without upper pins. Run `pip install -U` regularly and report a vulnerable dependency version if it affects StarNest.

## Not security issues

Scientific disagreement (membership, distance, extinction, mass-function results) is not a security matter. Open a normal issue for it. The DR3-against-DR4 validation status is documented in README section 7.

# Security

Report a vulnerability privately using GitHub's "Report a vulnerability" button in the Security tab. Do not open a public issue.

When exposing 2stroke to untrusted clients, bind it to loopback or a private interface behind an authenticated gateway, set `--api-key-file`, and keep `/metrics` off client networks. See [docs/SERVING.md](docs/SERVING.md) for prefix-cache tenant isolation notes.

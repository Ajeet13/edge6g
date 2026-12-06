# Security Policy

## Supported versions

`edge6g` is a benchmarking tool. It runs locally, makes no network requests at
import time, and stores no credentials. Only the latest release on `main` is
supported.

| Version | Supported |
|---|---|
| 0.1.x | ✅ |

## Reporting a vulnerability

Please **do not** open a public issue for a security problem.

Email **abinivesh.1203@gmail.com** with:

- a description of the issue and its impact,
- the smallest reproduction you can produce,
- the version, OS, and Python/torch versions from `edge6g doctor`.

You can expect an acknowledgement within 72 hours. If the issue is confirmed,
a fix will be released as soon as practical and you will be credited unless you
prefer otherwise.

## Scope notes

`edge6g` executes no untrusted serialised code, downloads no weights, and opens
no sockets. The realistic risk surface is:

- `torch.load`-style deserialisation in downstream forks,
- shelling out to `nvidia-smi` in `doctor.py` (fixed argv, no shell),
- reading JSON result files written by the tool itself.

If you find a path where untrusted input reaches any of those, that is in scope.

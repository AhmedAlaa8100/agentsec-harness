# Security policy

## Supported versions

Security fixes go into the latest minor release (`X.Y`). Older releases are not patched.

## Reporting a vulnerability

Please **do not open a public issue**. Report it privately through GitHub's private vulnerability reporting:
<https://github.com/AhmedAlaa8100/agentsec-harness/security/advisories/new>

Include what you found, how to reproduce it, and the version (`agentsec-harness --version`). You will get a
reply in the advisory thread; once a fix is released, the advisory is published with credit if you want it.

Note that agentsec-harness runs attack payloads against models on purpose: prompt injections succeeding
against a model under test are results, not vulnerabilities in this project.

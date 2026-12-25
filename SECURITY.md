# Security Policy

This policy covers RDNA2-AgenticMemory.cpp, including its Windows ROCm/HIP
runtime, server, web UI, native tool execution, router/MCP integration, media
workers, persistent storage, browser extension and release packaging.

## Reporting a vulnerability

If the repository's Security tab offers **Report a vulnerability**, use that
private channel. If it is unavailable, open a minimal issue requesting a private
reporting channel. Keep exploit details, credentials, personal data and private
archives out of that public request. This repository does not publish a dedicated
security email address or a guaranteed response time.

Include the affected version or commit, operating system and backend, relevant
configuration with secrets removed, impact, and reproduction steps. A small
reproducer or redacted log is helpful when available. Reports assisted by AI are
welcome and are evaluated against the evidence and affected source. Independently
check generated claims and omit unrelated speculative findings.

For a vulnerability in an inherited or third-party component, use that project's
reporting process as appropriate and identify how the issue affects this fork.
Do not assume an upstream policy applies to this repository.

## Covered components

Security-relevant defects can occur in any part of the distributed runtime,
including the following areas.

- Model, GGUF, tokenizer, image, audio and video parsing and native backends.
- HTTP authentication, routing, browser UI and extension behavior.
- Native tools, subprocesses, MCP, hooks, capability enforcement and approval
  handling.
- Media workers, reference uploads, artifact paths and job lifecycle handling.
- Cache restore, archive access, conversation/branch identity and persisted data.
- Launchers, optional application patchers, dependency loading and packaging.

Experimental or optional features remain within the reporting scope. Include
the required privileges and trust assumptions when reporting resource exhaustion,
data exposure or execution outside an intended boundary. Ordinary model mistakes
and the documented limits of a supported configuration can be reported as
functional issues.

## Trust boundaries and deployment

Model output, retrieved documents, media inputs and tool results may contain
hostile instructions or malformed data. A model-generated confirmation, a second
model proposal or a prompt instruction cannot authenticate the human owner.
Operating-system permissions and the configured process restrictions determine
what an executed tool or worker can access. An agent able to edit its own files
can also alter receipts stored with those files.

The runtime is intended for a trusted local operator. Keep it on loopback unless
LAN access is needed, configure authentication for shared access, and use an
encrypted transport when the network requires it. Conversation identifiers and
branch identifiers organize state and do not establish a tenant isolation
boundary. Deployments serving mutually untrusted users need independently
enforced isolation and access controls.

Archives, checkpoints, generated artifacts and logs can retain sensitive inputs
and outputs. Protect their directories, exported reports and backups with
appropriate access controls. Optional remote MCP servers and connected clients
may transmit data under their own configuration. Consult the release's offline
and network behavior documentation for the tested configuration.

## Release evidence and acceptance

Checksums and manifests identify artifact bytes and help detect changes when
their expected values come from a trusted source. They do not establish author
identity, code safety or an independent audit.

An `owner_accepted` receipt is an agent-generated record of a cited owner
directive and its scope. The current receipt format has no owner signature or
independent identity verification. Keep the actual authorization provenance
separate from automated test output, and retain failed, skipped and waived
criteria explicitly. Reproducing an acceptance label alone does not constitute
owner approval or a technical gate pass.

Current release notes describe the checks performed, inherited evidence and
known limitations. A passing fixture or workload establishes only its recorded
scope.

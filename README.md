# Hermes Epistemic

**Version:** 0.1.0  
**License:** MIT  
**Python:** 3.11+  
**Host:** Hermes Agent 1.1.0+ (Python Plugin SDK)

Hermes Epistemic is a standalone Hermes Agent plugin and a small Python library for explicit capability authorization, runtime-adapter contracts, epistemic observations, and append-only provenance.

It extends Hermes Agent without replacing or modifying its architecture.

## Architectural boundary

Hermes Agent remains responsible for:

- Tool registration and discovery.
- Tool argument validation.
- Tool dispatch and execution.
- Runtime lifecycle and session management.

Hermes Epistemic provides:

- Explicit agent and tool identities.
- Prime-backed capability definitions, assignments, and requirements.
- Pre-dispatch authorization through the Hermes SDK.
- Optional relational topology guards at the bridge boundary.
- Immutable observation records.
- An append-only, hash-chained audit ledger.
- Post-dispatch result records linked to their authorization events.

The SDK integration does **not** execute Hermes tools through `RuntimeAdapter`. It authorizes the host's proposed tool call and then observes the result Hermes reports. The adapter registry remains an independent integration boundary for runtimes that intentionally use the bridge's adapter execution path.

Capability primes are identifiers in a declared capability model. They are not cryptographic credentials, signatures, or proof of agent authenticity.

The audit ledger provides tamper-evident structure through its hash chain. It does not independently establish the truth of observations, the authenticity of a runtime, or the correctness of a tool result.

## Repository layout

```text
hermes-epistemic/
├── __init__.py
├── plugin.yaml
├── pyproject.toml
├── README.md
├── LICENSE
├── src/
│   └── hermes_epistemic/
│       ├── __init__.py
│       ├── adapters.py
│       ├── bridge.py
│       ├── capabilities.py
│       ├── entropy_audit.py
│       ├── hermes_plugin.py
│       ├── ledger.py
│       ├── memory_journal.py
│       ├── observations.py
│       ├── primitives.py
│       └── topology_guard.py
└── tests/
    ├── test_adapters.py
    ├── test_capabilities.py
    ├── test_entropy_audit.py
    ├── test_ledger.py
    ├── test_memory_journal.py
    ├── test_observations.py
    ├── test_primitives.py
    └── test_topology_guard.py
```

## Installation

The recommended personal plugin directory is:

```text
~/.hermes/plugins/hermes-epistemic/
```

Clone the repository directly into that directory:

```bash
mkdir -p ~/.hermes/plugins
git clone https://github.com/OWNER/hermes-epistemic.git \
  ~/.hermes/plugins/hermes-epistemic
```

Replace `OWNER` with the GitHub account or organization that hosts the repository.

Alternatively, copy the repository directory into `~/.hermes/plugins/` and ensure its directory name is `hermes-epistemic`.

Project-local plugins may be placed in:

```text
<project>/.hermes/plugins/hermes-epistemic/
```

Hermes project-local plugin loading is disabled by default. Enable it only for repositories you trust, using the host's documented `HERMES_ENABLE_PROJECT_PLUGINS` setting.

The plugin uses the Hermes SDK supplied by the host. It does not install or vendor Hermes Agent, and it has no mandatory third-party Python runtime dependencies for its core authorization and ledger path.

## Hermes SDK compatibility

The SDK integration uses the public `hermes_sdk` API:

- `Plugin` and `tool.before_call` for pre-dispatch authorization.
- `ToolBlock` to deny calls when authorization or audit persistence fails.
- `tool.finished` to observe completed, failed, or blocked tool calls.
- `SetupContext` and `HookContext.services` to access profile settings and plugin state.

The SDK is currently documented as beta and requires Hermes Agent 1.1.0 or later. Use the SDK shipped with the Hermes installation that will load the plugin.

## Configuration

Configure the plugin's settings in the active Hermes profile under the plugin entry `hermes-epistemic`. The SDK's `SettingsService` reads the plugin's `settings` block.

The required settings are:

| Setting | Meaning |
|---|---|
| `agent_identity` | Identity of the agent whose calls are being authorized. |
| `capability_definitions` | Declared capability identities and unique prime identifiers. |
| `capability_assignments` | Explicit capability assignments for agents. |
| `tool_requirements` | Required capability primes for each tool identity. |
| `capability_identities` | Explicit names-to-capability-identity mapping used by the bridge. |
| `tool_identities` | Explicit mapping from Hermes tool names to tool identities. |

Example configuration shape:

```yaml
plugins:
  entries:
    hermes-epistemic:
      enabled: true
      settings:
        agent_identity:
          namespace: agent
          identifier: hermes

        capability_definitions:
          - identity:
              namespace: capability
              identifier: filesystem.read
            prime: 2

        capability_assignments:
          - assignment_id:
              namespace: assignment
              identifier: hermes-default
            agent:
              namespace: agent
              identifier: hermes
            issued_by:
              namespace: authority
              identifier: local-root
            primes: [2]

        tool_requirements:
          - tool:
              namespace: tool
              identifier: read_file
            required_primes: [2]

        capability_identities:
          filesystem.read:
            namespace: capability
            identifier: filesystem.read

        tool_identities:
          read_file:
            namespace: tool
            identifier: read_file
```

This is an illustrative configuration, not a grant that should be copied blindly into a production profile. Replace the example identities and assignments with the authority model appropriate to the deployment. Configure only the Hermes tool names that should be governed by this plugin.

### Identity format

Each configured identity is represented as:

```yaml
namespace: tool
identifier: read_file
```

The namespace and identifier are validated by the core `Identity` type.

### Tool identity mapping

`tool_identities` maps the exact Hermes tool name received by the SDK hook to its configured `Identity`.

This replaces the legacy adapter-oriented `tool_bindings` setting for the Hermes SDK integration. Do not configure an adapter ID or operation name for a tool that Hermes itself dispatches. Adapter operation mappings belong to the separate `Bridge.execute()` path.

### Capability assignment rules

- Capability primes must be valid, unique prime numbers.
- Each assignment ID, agent identity, and issuer identity is an `Identity`.
- Assignment prime lists and requirement prime lists must be sorted and unique.
- Every assigned or required prime must exist in the capability definitions.
- The plugin fails closed when configuration is invalid or a tool name has no explicit identity mapping.

## Authorization and audit lifecycle

For each proposed tool call:

1. Hermes validates and prepares the tool call.
2. `tool.before_call` resolves the configured tool identity.
3. Hermes Epistemic fingerprints the arguments and asks `Bridge.authorize_tool()` for a decision.
4. The bridge appends either `hermes.tool.authorized` or `hermes.tool.denied`.
5. The plugin persists the ledger and pending correlation before returning.
6. If authorization is denied, or configuration/state/audit handling fails, the plugin returns `ToolBlock`.
7. If authorization succeeds, the plugin returns `None`; Hermes performs its normal dispatch.

When Hermes reports the outcome through `tool.finished`:

1. The plugin resolves the pending authorization by the exact `tool_call_id`.
2. It fingerprints the JSON result when possible.
3. It appends a `hermes.tool.result` event with provenance pointing to the authorization event.
4. It persists the updated ledger and removes the pending correlation.

A result hook runs after the external action. A failure to record a result cannot reverse that action. The plugin logs such failures and leaves the persisted pending correlation available for a repeated result event to retry.

The state envelope is stored through Hermes `StateService`, separately from plugin settings. Correlations are keyed by `tool_call_id`; task, session, and conversation identifiers are metadata only.

## State and integrity

The ledger is append-only within its API and hash-chained. Restoring persisted state verifies the ledger structure and event fingerprints. Invalid or unsupported stored state causes the plugin to fail closed; it does not silently replace a damaged ledger with an empty one.

The plugin serializes hook state transactions within its process. Deployments that run multiple independent plugin processes against a shared state backend should additionally ensure that the host state service provides suitable transaction or single-writer semantics.

## Core library modules

- `primitives.py` — identities, immutable JSON values, canonical serialization, and fingerprints.
- `capabilities.py` — capability definitions, assignments, requirements, and authorization decisions.
- `adapters.py` — declared runtime adapter contracts and deterministic registry.
- `bridge.py` — authorization, optional topology validation, adapter execution, observation construction, and audit orchestration.
- `observations.py` — immutable observation and source records.
- `topology_guard.py` — finite relational topology snapshots and validation.
- `ledger.py` — append-only event records and hash-chain integrity.
- `memory_journal.py` — memory traversal and preserved-route records.
- `entropy_audit.py` — finite information-loss measurement integration.

`entropy_audit.py` currently integrates with the separate `transformation` package. That optional module is not imported by the Hermes SDK authorization path. The core plugin path and other core modules use the Python standard library.

## Development and tests

The project has no mandatory runtime dependency list. Build tooling uses setuptools.

From the repository root:

```bash
python -m unittest discover -s tests -v
python -m compileall -q src tests
```

The entropy audit tests require the separate `transformation` package because the tests construct its `FiniteDistribution` and `FiniteMapping` types.

## Validate the Hermes plugin

Run these commands from the directory containing the repository, using the Hermes installation that will load it:

```bash
hermes plugins manifest ./hermes-epistemic
hermes plugins manifest ./hermes-epistemic --check
hermes plugins validate ./hermes-epistemic --require-sdk
```

The manifest command derives the declared SDK hook metadata from the exported `plugin` object. Review and commit any manifest changes it makes. `--check` verifies that the committed manifest matches the SDK declarations; it does not update it.

Then restart Hermes and confirm the plugin is listed:

```bash
hermes plugins list
hermes plugins show hermes-epistemic
```

Test first in a disposable Hermes profile. Verify both an authorized call and a denied call, and inspect the persisted plugin state before using the plugin in an important environment.

## Scope and limitations

Hermes Epistemic is an authorization and provenance extension. It is not:

- A replacement for Hermes Agent's tool registry or dispatcher.
- A runtime identity provider or cryptographic credential system.
- A guarantee that tool outputs are true.
- A replacement for host-level permissions, sandboxing, or operator review.
- A cryptographic signature or remote tamper-proof storage service.

The MIT-licensed core is designed to remain small, deterministic, and independent of vendor-specific runtime implementations.

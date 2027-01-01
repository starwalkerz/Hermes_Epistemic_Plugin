# Hermes Epistemic

**Version:** 0.1.0  
**License:** MIT  
**Runtime:** Hermes Agent  
**Language:** Python 3.11+

## Introduction

Hermes Epistemic is an independent epistemic integration plugin for [Hermes Agent](https://github.com/NousResearch/hermes-agent).

It provides a structured mechanism for evaluating tool operations, enforcing explicit capability authorization, recording execution outcomes, and preserving an auditable history of runtime activity.

The plugin introduces an epistemic layer between the agent's decision to invoke a tool and the host runtime's execution of that tool.

Its purpose is to make tool interactions more accountable, inspectable, and traceable without replacing the underlying agent architecture.

Hermes Epistemic operates through the documented Hermes SDK integration interfaces. Hermes Agent remains responsible for tool registration, execution, permissions, lifecycle management, and runtime dispatch.

The plugin does not modify, fork, or replace Hermes Agent.

## What Hermes Epistemic does

Hermes Epistemic establishes two complementary observation boundaries around tool execution.

**Before execution**, it evaluates whether the requested operation is represented by an available adapter and whether the operation has the required capability authorization.

**After execution**, it constructs an immutable observation of the outcome and records the corresponding audit information.

This creates a traceable relationship between:

- The requested operation.
- The adapter responsible for handling it.
- The capability authorizing the operation.
- The execution outcome.
- The resulting observation.
- The associated audit record.

The plugin coordinates these elements through a single bridge rather than introducing a replacement execution engine.

## What it provides

### 1. Capability authorization

Hermes Epistemic provides an explicit capability model for determining which operations are authorized.

Capabilities are represented using namespace-qualified identities and prime-backed mappings.

The authorization layer supports:

- Explicit capability registration.
- Capability-to-adapter identity mappings.
- Deterministic capability verification.
- Validation of operation requirements.
- Denial of unauthorized operations.

Prime-backed identities provide a deterministic mathematical representation for capability relationships. They do not independently grant permissions or replace the authorization rules.

### 2. Runtime adapters

Adapters provide the translation boundary between Hermes tool operations and Hermes Epistemic's internal contracts.

They allow the plugin to work with runtime capabilities without taking ownership of the underlying tools.

The adapter layer provides:

- Explicit adapter registration and lookup.
- Operation validation.
- Capability identity mapping.
- Runtime request translation.
- Structured execution results.

The host remains responsible for executing the actual tool.

### 3. Immutable observations

The observation subsystem represents execution outcomes as structured, immutable records.

Observations preserve the relationship between an operation, its execution result, and its associated provenance.

They provide a consistent representation for subsequent auditing and inspection.

### 4. Relational topology guards

The optional topology guard provides an additional structural validation boundary for relationships between registered entities and capabilities.

It allows relational constraints to participate in operation verification without making a graph framework or external topology service mandatory.

Topology checks complement capability authorization; they do not replace it.

### 5. Memory journal

The memory journal provides structured records and route-based associations for preserving relevant execution history.

It supports the organization and retrieval of recorded relationships without requiring an external vector database or embedding service.

### 6. Entropy auditing

The entropy audit subsystem provides an additional audit boundary for examining information-related integrity and consistency.

It is separate from the primary authorization mechanism and does not independently establish the authenticity of external information.

### 7. Append-only audit ledger

The ledger records audit events as an append-only history.

It provides a persistent record of the events represented by the plugin, supporting traceability and subsequent inspection.

The ledger is designed around deterministic records and explicit provenance rather than implicit agent memory.

## How it works

The integration follows the Hermes SDK lifecycle.

```text
              Hermes Agent
                   |
                   |
            Tool invocation
                   |
                   v
             tool.before_call
                   |
                   v
            Hermes Epistemic
                   |
          +--------+--------+
          |                 |
          v                 v
    Adapter lookup    Capability checks
          |                 |
          +--------+--------+
                   |
                   v
           Optional topology
                checks
                   |
                   v
           Authorization
                   |
          +--------+--------+
          |                 |
       Approved           Denied
          |                 |
          v                 v
    Host executes      Tool blocked
       operation
          |
          v
       tool.finished
          |
          v
    Immutable observation
          |
          v
     Append-only ledger
```

The sequence preserves the host's execution authority.

Hermes Epistemic evaluates and records operations; Hermes Agent executes them.

## Architecture

The project is organized into independent internal components:

| Module | Responsibility |
|---|---|
| `primitives.py` | Immutable values, identities and canonical representations |
| `capabilities.py` | Capability definitions and authorization |
| `adapters.py` | Runtime adapter contracts |
| `observations.py` | Structured execution observations |
| `topology_guard.py` | Optional relational validation |
| `memory_journal.py` | Memory records and route associations |
| `entropy_audit.py` | Information-related auditing |
| `ledger.py` | Append-only audit recording |
| `bridge.py` | Integration orchestration |
| `hermes_plugin.py` | Hermes SDK lifecycle integration |

The bridge coordinates the internal components while keeping their responsibilities separate.

## Installation

Hermes Epistemic is installed as an independent Hermes Agent plugin.

Place the plugin directory in:

```text
~/.hermes/plugins/hermes-epistemic/
```

The directory should contain the repository's plugin manifest, package metadata, source package, and required installation files.

From the Hermes Agent environment, validate and install the plugin using the supported plugin commands:

```bash
hermes plugins manifest
hermes plugins validate --require-sdk
hermes plugins install
hermes plugins enable
```

Consult the Hermes Agent documentation for the applicable plugin installation and SDK requirements.

## Design principles

Hermes Epistemic follows a deliberately minimal architecture.

- **Independent integration:** Hermes Agent remains unchanged.
- **Explicit authority:** capabilities must be represented and verified.
- **Deterministic foundations:** identities, serialization and validation follow explicit contracts.
- **Separation of concerns:** adapters, authorization, observations and auditing remain distinct.
- **Minimal dependencies:** the internal implementation uses the Python standard library.
- **Optional structural validation:** topology checks do not become mandatory infrastructure.
- **Traceable execution:** operations and their recorded outcomes remain associated.
- **Fail-closed authorization:** mandatory authorization failures do not silently become approvals.

The plugin does not require an external database, vector store, graph engine, or model provider as a mandatory runtime dependency.

## What Hermes Epistemic is not

Hermes Epistemic is not:

- A replacement for Hermes Agent.
- An alternative tool execution engine.
- A replacement for the host permission system.
- An autonomous agent or reasoning model.
- A guarantee that external information is truthful.
- A distributed consensus or cryptographic identity infrastructure.
- A substitute for operating-system security boundaries.

It provides an additional, explicit epistemic and authorization layer within the host's existing execution lifecycle.

## Testing and verification

The repository includes unit and integration tests for its internal components.

The initial source-tree baseline discovered 464 tests, with 3 errors and 1 skipped test.

The three errors concern:

1. Capability-registry validation ordering.
2. An unavailable `transformation.information` import.
3. A memory-journal route whose final record does not match its declared target.

These are documented as outstanding verification issues rather than hidden by weakening validation or introducing undeclared dependencies.

Python syntax compilation has passed. Full test-suite verification and Hermes SDK manifest validation remain outstanding.

## License

Hermes Epistemic is released under the MIT License.

See [LICENSE](LICENSE) for details.

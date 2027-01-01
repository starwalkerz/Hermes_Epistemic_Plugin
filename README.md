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

## Epistemic Substrate and Foundational Dependencies

Hermes Epistemic builds on a collection of independent, complementary projects. Rather than duplicating their responsibilities, it connects their capabilities through narrow runtime adapters and explicit contracts.

The architecture separates source provenance, governance, mathematical identity, structural relationships, and information transformation.

### SourceKernel — Source and Observation Foundation

[SourceKernel](https://github.com/starwalkerz/SourceKernel) provides the source and observation foundation.

It establishes explicit representations for:

- Source identity and source descriptors.
- Source acquisition and provenance.
- Immutable observations.
- Observation validation.
- Relationships between observations and their originating sources.
- Explicit adapter selection and incremental validation.

Hermes Epistemic uses this foundation to represent information obtained through tools and external data endpoints.

The distinction between a source and an observation is fundamental: recording an observation does not establish that its contents are true, accurate, complete, or trustworthy.

Hermes Epistemic preserves this distinction throughout its execution and audit lifecycle.

SourceKernel remains an independent substrate. Hermes Epistemic adapts to its existing contracts rather than modifying or reimplementing its responsibilities.

### REFLEXIVE — Governance and Evidence Foundation

[REFLEXIVE](https://github.com/starwalkerz/Reflexive-) provides the governance and evidence-oriented foundation.

It supplies conceptual and structural foundations for:

- Assertions and references.
- Evidence representation.
- Transformation records.
- Explicit contracts.
- Contract validation.
- Governance and audit ledgers.

Hermes Epistemic uses this layer to structure the relationship between assertions, supporting evidence, transformations, and recorded execution events.

This makes it possible to distinguish what an agent asserts, what evidence is available, which transformations have occurred, and which contracts have been evaluated.

REFLEXIVE is not an LLM or an independent truth oracle. Its purpose is explicit governance, evidence organization, and contract-based validation.

### Logos — Mathematical Identity and Capability Representation

[Logos-Spermatikos](https://github.com/starwalkerz/Logos-Spermatikos) provides prime-based mathematical identity and composition primitives.

Hermes Epistemic uses prime divisibility as a deterministic mechanism for representing and evaluating capability relationships.

This provides a compact mathematical foundation for capability identity and operation gating.

Prime representation alone does not grant authority. Authorization still depends on explicit capability definitions, registered mappings, and the applicable validation contracts.

### Relational Topology — Structural Relationships

The relational topology layer provides structural validation of relationships between entities, capabilities, and recorded information.

It distinguishes:

- Membership from connectivity.
- Directed from undirected relationships.
- Typed relationships from untyped associations.
- Structural properties from authorization decisions.

Topology guards report structural facts and evaluate explicitly defined constraints. They do not independently authorize tool execution.

### Zeta_Transformation — Information Transformation and Entropy

[Zeta_Transformation](https://github.com/starwalkerz/Zeta_Transformation) provides the mathematical foundation for quantitative analysis of information transformation.

Hermes Epistemic uses this substrate in its information-compression and compaction analysis.

The intended measurement is the exact entropy loss between representations, calculated using rational arithmetic (`Fraction`) rather than approximate floating-point comparisons.

This provides quantitative evidence about information discarded during a transformation.

Entropy measurements do not establish semantic equivalence, truth, or the importance of retained information. They describe a measurable property of the transformation.

## How the Substrates Work Together

The projects have separate responsibilities and are connected through Hermes Epistemic's integration boundary.

| Substrate | Primary responsibility | Hermes Epistemic use |
|---|---|---|
| SourceKernel | Sources, observations and provenance | Source-aware observation construction and validation |
| REFLEXIVE | Assertions, evidence, contracts and governance | Evidence relationships and governance records |
| Logos | Prime-based identities and composition | Capability representation and divisibility checks |
| Relational topology | Structural relationships | Optional topology constraints |
| Zeta_Transformation | Mathematical information transformation | Quantitative entropy-loss analysis |
| Hermes Agent | Agent runtime and tool execution | Host SDK and execution lifecycle |

No substrate is replaced by another. Each provides a distinct mathematical or operational responsibility.

## Execution and Evidence Lifecycle

The combined architecture follows a consistent lifecycle:

1. Hermes Agent initiates a tool operation through its existing SDK.
2. Hermes Epistemic identifies the applicable adapter and operation.
3. Capability identities and their explicit mappings are evaluated using the Logos-based representation.
4. Applicable REFLEXIVE contracts and optional relational topology constraints are evaluated.
5. The host runtime retains responsibility for executing approved operations.
6. SourceKernel contracts are used to represent source identity, provenance, and resulting observations.
7. Hermes Epistemic constructs immutable execution observations.
8. REFLEXIVE provides the governance and evidence framework for recording and relating relevant events.
9. The plugin's append-only audit ledger preserves its recorded execution history.
10. Where information transformation or compaction is involved, Zeta_Transformation provides quantitative entropy-loss analysis.

The result is a layered integration in which execution, authorization, observation, evidence, and information transformation remain distinct.

## Architectural Independence

All substrate repositories remain independently maintained projects.

Hermes Epistemic does not modify:

- Hermes Agent.
- SourceKernel.
- REFLEXIVE.
- Logos-Spermatikos.
- Zeta_Transformation.

Integration occurs within Hermes Epistemic through its own adapters and bridge.

This preserves independent development, clear ownership, replaceable integration boundaries, and the ability to evolve each mathematical substrate without restructuring the Hermes Agent host.

## Architectural Objective

The objective is to give Hermes Agent an additional epistemic infrastructure for representing capabilities, evaluating explicit contracts, preserving provenance, recording evidence, and examining information transformations.

It does not attempt to make the agent inherently truthful or autonomous.

Instead, it makes the processes surrounding tool use and information handling more explicit, structured, measurable, and auditable.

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

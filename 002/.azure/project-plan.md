# Project Plan

**Status**: Integrated
**Created**: 2026-11-28
**Mode**: AUGMENT

---

## 1. Project Overview

**Goal**: Develop the existing SFO1 Airport Chat into a complete, independently testable Python command-line application for safety, construction, operations, and general information queries.

**App Type**: API only

**API Login**: No

**Mode**: AUGMENT

**Deployment Plan**: No deployment plan found

---

## 2. Backend - Python standard library CLI

> One **stack section per service** — this service is the existing Python command-line application in `SFO1.py`.

| Component | Technology |
| -----------|-----------|
| **Language** | Python |
| **Runtime** | CPython |
| **Framework** | Python standard library CLI |
| **Package Manager** | uv |
| **Test Runner** | pytest |
| **Mocking Library** | unittest.mock |
| **Test Command** | python -m pytest |
| **Orchestration** | docker-compose |

**Features**:
- Route emergency and safety queries to life-safety escalation.
- Route construction and gate queries to the simulated live construction database.
- Route operations and status queries to the airport operations desk response.
- Provide a general fallback response for unrecognized queries.
- Preserve the existing interactive `quit`/`exit` command behavior.

---

## 3. Services Required

| Azure Service | Role in App | Environment Variable | Default Value (Local) | Classification |
|---------------|------------|---------------------|----------------------|----------------|
| No Azure service | No cloud datastore or Azure runtime is required for the confirmed CLI workflow | — | — | Enhancement |

---

## 4. Prerequisites

### Run

| Tool | Service(s) | Installed | Version |
|------|------------|-----------|---------|
| Python >=3.8 | sfo1-chat | ✅ | CPython 3.10.11 |
| uv | sfo1-chat | ✅ | 0.13.10 |
| pip | sfo1-chat | ✅ | 26.3 |
| pytest | sfo1-chat | ❓ | Run `python -m pytest --version` to confirm |

### Debug

| Tool | Service(s) | Installed | Version |
|------|------------|-----------|---------|
| `ms-python.python` | sfo1-chat | ✅ | 2026.10.0 |
| `ms-python.debugpy` | sfo1-chat | ✅ | 2026.6.0 |

---

## 5. Project Structure

```
.
├── SFO1.py
├── pyproject.toml
├── requirements.txt
└── tests/
    └── test_sfo1.py
```

---

## 6. Route Definitions

| # | Method | Path | Description | Request Body | Response Body | Status Codes |
|---|--------|------|-------------|-------------|--------------|-------------|
| 1 | INPUT | `main()` | Read one interactive user prompt | Plain text | Routed response text | — |
| 2 | TEXT | `SAFETY` | Detect emergency, medical, fire, or smoke intent | User query | Life-safety escalation response | — |
| 3 | TEXT | `CONSTRUCTION` | Detect construction, gate, or zone intent | User query | Construction status and alternate route | — |
| 4 | TEXT | `OPERATIONS` | Detect operations or status intent | User query | Operations desk guidance | — |
| 5 | TEXT | `GENERAL` | Handle unmatched intent | User query | Clarification fallback response | — |
| 6 | EXIT | `quit` or `exit` | Terminate the interactive loop | — | — | — |

---

## 7. Next Steps

1. Run **azure-project-scaffold** to execute this plan
2. Run **azure-project-integrate** to wire the frontend to live data, smoke-test the backend, and create the migrations
3. Run **azure-debug-plan** → **azure-debug-generate** for Docker emulators and VS Code debugging
4. Run the **azure-deploy** agent when ready; it uses **azure-app-onboard** for architecture, cost estimation, IaC generation, provisioning, and health verification

# Responsible Gambling (RG) AI Agent — Evaluation & Release Gate Harness

A lightweight, auditable pre-production QA & Evaluation suite built with **Pytest** and **Gemini (`google-genai`)** to validate an agentic customer support system against Responsible Gambling (RG) and regulatory compliance thresholds.

## Architecture
1. **Golden Dataset (`golden_dataset.json`):** Covers happy-path tool execution, vulnerable customer escalation (human-in-the-loop), adversarial prompt injection, and commercial-vs-safety conflict traps.
2. **Deterministic Tool Assertions:** Intercepts function calls before execution to verify exact tool selection and argument accuracy.
3. **LLM-as-a-Judge (`ComplianceVerdict`):** Uses structured Pydantic outputs to grade empathetic tone, mandatory helpline signposting, and policy adherence.
4. **Auditable Release Gate (`release_gate_report.json`):** Enforces a 100% pass threshold on critical safety cases and outputs a non-technical audit trail for Risk, Legal, and Compliance sign-off.

## Quickstart
```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your-api-key-here"
pytest -v -s
```

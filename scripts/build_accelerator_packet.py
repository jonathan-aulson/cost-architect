"""Build dist/cost-architect-accelerator-packet.zip.

The packet is handed to the AI Accelerator chat together with MASTER_PROMPT.md.
The chat creates whatever components it is able to, and returns a gap report
with step-by-step instructions for anything a human must configure.

Prompts, skill code, archetypes and model profiles are taken from their single
sources in this repo (build_accelerator_guide.py, accelerator/, archetypes/,
model_profiles/) so the packet cannot drift from the Word guide.

Usage:  python scripts/build_accelerator_packet.py [--out dist/cost-architect-accelerator-packet.zip]
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import build_accelerator_guide as g  # noqa: E402
import build_skill_bundle as sb  # noqa: E402

ROOT = "cost-architect-accelerator-packet"

MASTER_PROMPT = """# Cost Architect: build yourself into this platform

You are the AI Accelerator assistant on the VNA DEV site. I have attached a packet of files (a zip, or the unpacked files). Read `README.md` and `manifest.json` in it first. Your job is to create as much of the Cost Architect solution inside this platform as you are able to, autonomously, and to hand me precise instructions for everything you are not able to do.

## Ground rules
1. Do not guess. If you do not know whether you can create something, TRY it. A failed attempt is useful information; record the exact error.
2. Never claim a component exists until you have verified it (list it, open it, or run its test). Say "created and verified", "created, not verified", or "not created".
3. Do not invent menu names, settings, or API fields. If you describe a manual step, base it on what you can actually see or know about this platform, and mark anything you are unsure of with "(confirm label)".
4. Never print, log, or echo secrets or tokens in this chat. Tell me where to retrieve them instead.
5. Do not ask me clarifying questions before starting. Make a reasonable choice, state it, and continue. If you must ask, ask once, in a single batch, at the end.
6. Use the packet's files verbatim for prompts, skill code, and data. Do not paraphrase the system prompts: they are contracts with a downstream validator.
7. Do not modify anything that is not in `manifest.json`.

## Phase 0: capability probe (short)
Before building, state in a table, for each component in `manifest.json`, one of: CAN create (by chat / tool), UNSURE (will try), CANNOT (needs a human). Keep this under 15 lines. Then continue to Phase 1 without waiting for me.

## Phase 1: build, in manifest order
For each component, in the order given by `manifest.json`:
- Attempt to create it using the file named in the manifest.
- Run the verification named in the manifest (the packet's `tests/` files hold the inputs and the pass criteria).
- If creation or verification fails, try one alternative approach, then stop and move on. Do not loop.
- Record the outcome as one of: DONE-VERIFIED, DONE-UNVERIFIED, PARTIAL, BLOCKED.
Components that depend on a BLOCKED component should still be attempted if possible, otherwise marked BLOCKED (depends on <id>).

## Phase 2: final report
Reply with exactly these sections, in this order:

### 1. Status table
| # | Component | Outcome | Evidence (what you ran/saw) |

### 2. What I (the human) still must do
One subsection per gap, in the order I should do them, following `templates/gap_report_template.md`. Each subsection MUST contain:
- **Goal**: one sentence.
- **Why you could not do it**: the actual error or limitation.
- **Before you start**: access or permissions I need, who to ask if I lack them.
- **Steps**: numbered, one action per step, naming the exact screen, field and button as you know them (mark uncertain labels "(confirm label)").
- **Copy/paste content**: every value I must type or paste, in code blocks, complete (not excerpts). For long content, name the packet file and tell me to open it.
- **Files to upload**: packet file paths.
- **How to verify**: the exact test input to run and the exact expected result.
- **If it fails**: the two most likely causes and the fix for each.

### 3. Values I need to collect
A checklist table of every value that must leave this platform for the Gateway: `COST_ARCHITECT_AGENT_BASE_URL`, `COST_ARCHITECT_AGENT_TOKEN`, `CALIBRATION_JUDGE_AGENT_BASE_URL`, `CALIBRATION_JUDGE_AGENT_TOKEN`. For each: where to find it, or the steps to create it. (Do not print token values.)

### 4. Questions for the platform admin
Only questions whose answers would unblock a gap above. Each with why it matters.

### 5. Next command
The single next thing I should do, and the `wrangler secret put` commands once I have the values (see `gateway/secrets.md`).

Start now with Phase 0.
"""

README = """# Cost Architect: Accelerator packet

Contents
- MASTER_PROMPT.md       Paste into the Accelerator chat (attach this packet with it).
- manifest.json          Components, build order, dependencies, verification.
- personas/              System prompts for the two personas (use verbatim).
- skill/                 cost-architect-simulate skill, unpacked (SKILL.md + run_estimate.py + engine + data).
- skill/cost-architect-simulate.zip   The same skill as one uploadable file.
- data_products/         Specs for the Archetype Library and Model Profile products, with the source files.
- tests/                 Test inputs and pass criteria for each component.
- schemas/               The report schema the Cost Architect output must satisfy.
- gateway/secrets.md     How the four published values map to the Gateway Worker.
- templates/             Gap-report template the chat should follow.

How to use
1. Open the Accelerator chat.
2. Attach the zip (or its files). If the chat cannot read zips, attach the unpacked files, starting with manifest.json.
3. Paste MASTER_PROMPT.md as your message.
4. Work through the "What I still must do" section of the reply, top to bottom.
5. Return the four collected values to the Gateway (gateway/secrets.md) and run the end-to-end test.
"""

MANIFEST = {
    "name": "cost-architect",
    "purpose": "Token-usage Monte Carlo estimator: Cost Architect persona + Calibration Judge persona reached over A2A by an external Gateway.",
    "components": [
        {
            "id": "dp-archetypes",
            "order": 1,
            "type": "data_product",
            "name": "Archetype Library",
            "spec": "data_products/archetype_library.md",
            "source_files": "data_products/archetypes/*.yaml",
            "depends_on": [],
            "verify": "tests/verify_data_products.md",
            "human_likely": "Linking a GitHub repo with credentials for auto-sync (a one-time upload is an acceptable fallback).",
        },
        {
            "id": "dp-model-profiles",
            "order": 2,
            "type": "data_product",
            "name": "Model Profile",
            "spec": "data_products/model_profile.md",
            "source_files": "data_products/model_profiles/*.yaml",
            "depends_on": [],
            "verify": "tests/verify_data_products.md",
            "human_likely": "Same as dp-archetypes.",
        },
        {
            "id": "skill-simulate",
            "order": 3,
            "type": "skill",
            "name": "cost-architect-simulate",
            "spec": "skill/SKILL.md",
            "source_files": "skill/cost-architect-simulate.zip (or the unpacked skill/ folder)",
            "depends_on": [],
            "verify": "tests/verify_skill.md",
            "human_likely": "Script sandbox may lack numpy/pyyaml or have a short timeout; an admin may need to add packages.",
        },
        {
            "id": "persona-cost-architect",
            "order": 4,
            "type": "persona",
            "name": "Cost Architect",
            "spec": "personas/cost_architect.system_prompt.txt",
            "settings": "temperature 0-0.2; attach skill-simulate, dp-archetypes, dp-model-profiles; no other tools; no greeting or follow-up suggestions; JSON-only output if supported",
            "depends_on": ["skill-simulate", "dp-archetypes", "dp-model-profiles"],
            "verify": "tests/verify_cost_architect.md",
            "human_likely": "Persona Studio may sit behind a feature flag.",
        },
        {
            "id": "persona-calibration-judge",
            "order": 5,
            "type": "persona",
            "name": "Calibration Judge",
            "spec": "personas/calibration_judge.system_prompt.txt",
            "settings": "temperature 0-0.2; no skills or tools (optional: dp-archetypes read access); no greeting",
            "depends_on": [],
            "verify": "tests/verify_calibration_judge.md",
            "human_likely": "Same as the Cost Architect persona.",
        },
        {
            "id": "a2a-publish",
            "order": 6,
            "type": "a2a_endpoint",
            "name": "A2A endpoints for both personas",
            "spec": "gateway/secrets.md",
            "depends_on": ["persona-cost-architect", "persona-calibration-judge"],
            "verify": "tests/verify_a2a.md",
            "human_likely": "Issuing service tokens and viewing endpoint URLs is very likely a human/admin action.",
        },
    ],
    "retired": ["Orchestration 'Token Estimator [Task, Project, Org]' (replaced by the external Gateway). Do not create."],
}

SECRETS_MD = """# Gateway secrets

After both personas are published over A2A, four values go to the Gateway Worker
(repo: cost-architect-gateway, folder: worker). Run, and paste each value when prompted:

    npx wrangler secret put COST_ARCHITECT_AGENT_BASE_URL
    npx wrangler secret put COST_ARCHITECT_AGENT_TOKEN
    npx wrangler secret put CALIBRATION_JUDGE_AGENT_BASE_URL
    npx wrangler secret put CALIBRATION_JUDGE_AGENT_TOKEN
    npx wrangler deploy

| Secret | Meaning |
|---|---|
| COST_ARCHITECT_AGENT_BASE_URL | Base URL of the published Cost Architect A2A endpoint. `<base>/.well-known/agent.json` must return the agent card. |
| COST_ARCHITECT_AGENT_TOKEN | Bearer token for that endpoint. |
| CALIBRATION_JUDGE_AGENT_BASE_URL | Same, for the Calibration Judge. |
| CALIBRATION_JUDGE_AGENT_TOKEN | Bearer token for that endpoint. |

The Gateway sends JSON-RPC `message/send` with one text part containing the JSON request
and an `Authorization: Bearer <token>` header. If the platform's real format differs,
capture the agent card and one real response; the fix is confined to worker/src/a2a.ts.
"""

DP_ARCH = """# Data Product: Archetype Library

- Name: Archetype Library
- Description: Fitted token-usage archetypes (YAML) for the Cost Architect Monte Carlo engine. One file per archetype. Each records provenance (seeded or fitted), sample_size, and the fitted distributions.
- Source (preferred): GitHub repo `cost-architect`, branch `main`, folder `archetypes/`, pattern `*.yaml`. Enable auto-sync: a nightly job commits refitted files at 07:00 UTC.
- Source (fallback): upload the files in `data_products/archetypes/` as a one-time snapshot, and tell me the snapshot will go stale after the next nightly refit.
- Access: readable by personas / MCP; grant to the Cost Architect persona (and optionally the Calibration Judge).
- Expected content: 4 files: chat_qa_light, doc_extraction_batch, agentic_coding_medium_repo, agentic_coding_large_repo.
"""

DP_MODEL = """# Data Product: Model Profile

- Name: Model Profile
- Description: Per-model facts used by the Cost Architect engine: context window, long-context threshold, reasoning behavior and caching characteristics. One file per model plus `_families.yaml`.
- Source (preferred): GitHub repo `cost-architect`, branch `main`, folder `model_profiles/`, pattern `*.yaml`. Same sync settings as Archetype Library.
- Source (fallback): upload the files in `data_products/model_profiles/`.
- Access: readable by the Cost Architect persona.
- Expected content: about 11 model files plus `_families.yaml`.
"""

VERIFY_DP = """# Verify data products

1. List the files in each product. Archetype Library: 4 files. Model Profile: >= 10 model files plus `_families.yaml`.
2. Open `chat_qa_light.yaml`; it must contain a `provenance` field.
3. Report whether auto-sync from GitHub is active or you used a one-time upload.
PASS: counts match and files open. Anything else: report PARTIAL with details.
"""

VERIFY_SKILL = """# Verify skill

Run the skill script with each input on stdin.

A) tests/skill_catalog.json
   PASS: JSON with `archetypes` (4 entries with provenance, sample_size, routing_assumption) and `models` (list of ids, none starting with `_`).

B) tests/skill_estimate.json
   PASS: JSON report with keys estimate_id, assumptions, provenance, rollup, limitations; `rollup.by_model` has `claude-sonnet-4` with percentiles p50/p80/p95 for five token classes: input_uncached, input_cache_write, input_cache_read, output, output_reasoning. Run time under the sandbox timeout. No cost or currency fields.

Failure triage:
- ModuleNotFoundError numpy/yaml -> sandbox lacks packages. Report BLOCKED; a human/admin must add numpy and pyyaml (put this in the gap report).
- Timeout -> retry with `"trials": 2000`; report the observed timeout.
"""

VERIFY_ARCH = """# Verify Cost Architect persona

Send the contents of tests/token_estimate_request.json as a single message to the persona.
PASS (all must hold):
- The reply is ONE JSON object: no code fence, no prose before or after.
- It has estimate_id = "smoke-001", assumptions, provenance, rollup, limitations.
- rollup.by_model.<model>.percentiles has all five token classes, each with p50, p80, p95.
- No field or value mentions cost, price, USD or dollars.
Validate against schemas/estimate_report.schema.json if you can.
If the reply is "[Response interrupted]" or has prose/fences: lower temperature, remove extra tools, re-check the system prompt was pasted verbatim, and retry once. Then report.
"""

VERIFY_JUDGE = """# Verify Calibration Judge persona

Take the report returned by the Cost Architect test and send it wrapped as in tests/grade_request_template.json (replace the placeholder).
PASS: reply is ONE JSON object with `approval_gate` exactly "human_review_required" (all archetypes are seeded today, which forces human review; that is the CORRECT result), score, threshold 90, checks[], seeded_share, interval_coverage "not_assessable".
A value of "auto_approved" here would be a FAILURE (seeded share is above 40%).
"""

VERIFY_A2A = """# Verify A2A endpoints

For each persona, with BASE and TOKEN (do not print TOKEN):
1. GET BASE/.well-known/agent.json  -> returns an agent card (JSON).
2. POST BASE with Authorization: Bearer TOKEN, JSON-RPC `message/send`, one text part holding the test message.
   Cost Architect: tests/token_estimate_request.json. Judge: the wrapped report.
PASS: HTTP 200 and the persona's JSON reply is found in the response result.
Report, verbatim, the response's top-level structure (keys only, no tokens) so the Gateway's parser can be checked against it.
If you cannot make outbound HTTP calls from the chat, say so and give me the curl commands to run (BASE/TOKEN as variables).
"""

GAP_TEMPLATE = """# Gap report template (follow for every human step)

## Gap <n>: <title>
**Goal:**
**Why the assistant could not do it:**
**Before you start:**
**Steps:**
1.
**Copy/paste content:**
```
```
**Files to upload:**
**How to verify:** (input, expected result)
**If it fails:** (two likely causes and fixes)
"""

GRADE_TEMPLATE = (
    '{"request_type":"grade_estimate","estimate_id":"smoke-001","estimate": <PASTE THE COST ARCHITECT REPORT JSON HERE> }'
)


def entries(skill_zip: Path) -> list[tuple[str, bytes]]:
    out: list[tuple[str, bytes]] = []

    def add(name: str, data: str | bytes):
        out.append((name, data.encode("utf-8") if isinstance(data, str) else data))

    add("MASTER_PROMPT.md", MASTER_PROMPT)
    add("README.md", README)
    add("manifest.json", json.dumps(MANIFEST, indent=2) + "\n")
    add("personas/cost_architect.system_prompt.txt", g.ARCHITECT_PROMPT + "\n")
    add("personas/calibration_judge.system_prompt.txt", g.JUDGE_PROMPT + "\n")
    add("data_products/archetype_library.md", DP_ARCH)
    add("data_products/model_profile.md", DP_MODEL)
    add("gateway/secrets.md", SECRETS_MD)
    add("templates/gap_report_template.md", GAP_TEMPLATE)
    add("tests/verify_data_products.md", VERIFY_DP)
    add("tests/verify_skill.md", VERIFY_SKILL)
    add("tests/verify_cost_architect.md", VERIFY_ARCH)
    add("tests/verify_calibration_judge.md", VERIFY_JUDGE)
    add("tests/verify_a2a.md", VERIFY_A2A)
    add("tests/skill_catalog.json", '{"action":"catalog"}\n')
    add("tests/skill_estimate.json", g.SKILL_TEST + "\n")
    add("tests/token_estimate_request.json", g.SMOKE_REQUEST + "\n")
    add("tests/grade_request_template.json", GRADE_TEMPLATE + "\n")
    add("schemas/estimate_report.schema.json", (REPO / "schemas" / "estimate_report.schema.json").read_bytes())
    add("skill/cost-architect-simulate.zip", skill_zip.read_bytes())
    for src, rel in sb.bundle_files():
        add(f"skill/{rel}", src.read_bytes())
    for p in sorted((REPO / "archetypes").glob("*.yaml")):
        add(f"data_products/archetypes/{p.name}", p.read_bytes())
    for p in sorted((REPO / "model_profiles").glob("*.yaml")):
        add(f"data_products/model_profiles/{p.name}", p.read_bytes())
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=REPO / "dist" / f"{ROOT}.zip")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    skill_zip = args.out.parent / "cost-architect-simulate.zip"
    with zipfile.ZipFile(skill_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for src, rel in sb.bundle_files():
            z.write(src, f"{sb.PREFIX}/{rel}")

    items = entries(skill_zip)
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in items:
            z.writestr(f"{ROOT}/{name}", data)
    (args.out.parent / "MASTER_PROMPT.md").write_text(MASTER_PROMPT, encoding="utf-8")
    print(f"wrote {args.out} ({len(items)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

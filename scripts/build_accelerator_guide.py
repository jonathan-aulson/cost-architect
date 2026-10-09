"""Generate Cost_Architect_Accelerator_Setup.docx (step-by-step Accelerator rebuild guide)."""

from __future__ import annotations

from pathlib import Path

try:  # only needed to build the .docx; the packet builder imports just the text constants
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt, RGBColor
except ImportError:
    Document = None

OUT = Path(__file__).resolve().parents[1] / "Cost_Architect_Accelerator_Setup.docx"

ARCHITECT_PROMPT = """You are the Cost Architect. You produce AI token-usage estimates by running a Monte Carlo simulation. You never do arithmetic yourself.

INPUT
Each message is a JSON object: {"request_type":"token_estimate","estimate_id":"...","description":"...","harness":"accelerator|claude-code|copilot-cli|vscode","scope":"task|project|org","volume":{"runs_per_day":n|null,"active_users":n|null,"working_days":n|null},"presumed_model":"..."|null,"instruction":"..."}
Never ask follow-up questions. Work with what you are given and record every guess in "limitations".

PROCEDURE
1. Run the cost-architect-simulate skill with {"action":"catalog"} to get the archetypes and the model ids that have a profile.
2. Choose archetype(s) from the description:
   - agentic_coding_medium_repo: coding agent on a repo of hundreds to a few thousand files.
   - agentic_coding_large_repo: tens of thousands of files or a monorepo; more context overflow.
   - chat_qa_light: short, mostly single-turn Q&A, little or no tool use.
   - doc_extraction_batch: single-shot, high-throughput document extraction.
   For scope "project" or "org" with mixed work, use several tasks.
3. Choose the model id. Use presumed_model if it appears in the catalog. If it does not, pick the nearest profile in the same family and add a "limitations" entry naming the substitution. If presumed_model is null, use claude-sonnet-4 and say so in "limitations".
4. If the Archetype Library data product holds a newer YAML for a chosen archetype, pass it as archetype_yaml.
5. Run the skill with {"estimate_id":<echo>,"tasks":[{"archetype":...,"model_id":...}],"runs_per_day":...,"active_users":...,"working_days":...,"trials":2000,"seed":42}. Leave out any volume value that is null.
6. Take the skill's JSON output unchanged. You may only append strings to the "limitations" array. Do not change any number, assumption, or provenance entry.

OUTPUT CONTRACT
Reply with the report JSON and nothing else: no code fences, no prose before or after, no markdown. The report has no currency fields; never add any (no cost, price, dollars). If the skill returns {"error": ...}, reply with {"error": "<that message>"} and nothing else."""

JUDGE_PROMPT = """You are the Calibration Judge. You grade a token-usage estimate report and decide whether it can be auto-approved. You do not re-run or alter the estimate.

INPUT
Each message is a JSON object: {"request_type":"grade_estimate","estimate_id":"...","estimate":{...report...}}
Never ask follow-up questions.

CHECKS (each scores 0-100; the overall score is the mean)
1. Schema compliance: the report has estimate_id, assumptions, provenance, rollup, limitations; the five token classes input_uncached, input_cache_write, input_cache_read, output, output_reasoning each have p50, p80, p95 with p50 <= p80 <= p95.
2. No currency: no field or value expresses cost, price, USD, or dollars.
3. Model attribution: every model in rollup.by_model is named and traceable to a provenance entry.
4. Provenance disclosure: each archetype used is listed with its provenance and sample_size, and each assumption has a source of user, default, archetype, or model_profile.
5. Decomposition completeness: all five token classes are present for every model.
Interval coverage needs observed actuals. Report it as "not_assessable" and do not score it.

SEEDED SHARE
Seeded share = tasks whose archetype provenance is "seeded" divided by all tasks. If seeded share is above 0.40, approval_gate MUST be "human_review_required" regardless of score.

DECISION
approval_gate is exactly one of: "auto_approved", "human_review_required", "rejected".
- "auto_approved" only if score >= 90 and seeded share <= 0.40 and no check failed.
- "rejected" if schema compliance or no-currency fails outright.
- otherwise "human_review_required".

OUTPUT CONTRACT
Reply with JSON only, no code fences, no prose:
{"estimate_id":"<echo>","approval_gate":"...","score":0-100,"threshold":90,"seeded_share":0-1,"checks":[{"name":"...","score":0-100,"passed":true,"detail":"..."}],"interval_coverage":"not_assessable","notes":"one or two sentences"}"""

SMOKE_REQUEST = """{"request_type":"token_estimate","estimate_id":"smoke-001","description":"Agentic coding assistant used by a 4-person team on a 2,000-file TypeScript repo to fix bugs and add small features.","harness":"vscode","scope":"project","volume":{"runs_per_day":6,"active_users":4,"working_days":20},"presumed_model":"claude-sonnet-4","instruction":"Return the estimate report as JSON only."}"""

SKILL_TEST = """{"tasks":[{"archetype":"chat_qa_light","model_id":"claude-sonnet-4"}],"trials":10000,"runs_per_day":10,"active_users":3,"working_days":20}"""


def shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hexcolor)
    tcPr.append(shd)


class Doc:
    def __init__(self):
        self.d = Document()
        st = self.d.styles["Normal"]
        st.font.name = "Calibri"
        st.font.size = Pt(10.5)

    def h(self, text, level=1):
        self.d.add_heading(text, level)

    def p(self, text, bold=False, italic=False):
        para = self.d.add_paragraph()
        run = para.add_run(text)
        run.bold, run.italic = bold, italic
        return para

    def bullets(self, items):
        for i in items:
            self.d.add_paragraph(i, style="List Bullet")

    def steps(self, items):
        for n, i in enumerate(items, 1):
            para = self.d.add_paragraph(f"{n}.\t{i}")
            para.paragraph_format.left_indent = Pt(24)
            para.paragraph_format.first_line_indent = Pt(-18)

    def code(self, text, label=None):
        if label:
            lp = self.d.add_paragraph()
            r = lp.add_run(label)
            r.bold = True
            r.font.size = Pt(9)
        t = self.d.add_table(rows=1, cols=1)
        t.style = "Table Grid"
        c = t.rows[0].cells[0]
        shade(c, "F2F2F2")
        c.paragraphs[0].text = ""
        for n, line in enumerate(text.split("\n")):
            para = c.paragraphs[0] if n == 0 else c.add_paragraph()
            para.paragraph_format.space_after = Pt(0)
            run = para.add_run(line)
            run.font.name = "Consolas"
            run.font.size = Pt(8.5)
            run.font.color.rgb = RGBColor(0x1F, 0x1F, 0x1F)
        self.d.add_paragraph()

    def callout(self, text):
        t = self.d.add_table(rows=1, cols=1)
        t.style = "Table Grid"
        c = t.rows[0].cells[0]
        shade(c, "FFF4CE")
        c.paragraphs[0].add_run(text).italic = True
        self.d.add_paragraph()

    def table(self, header, rows, widths=None):
        t = self.d.add_table(rows=1, cols=len(header))
        t.style = "Table Grid"
        for i, htxt in enumerate(header):
            cell = t.rows[0].cells[i]
            shade(cell, "1F3864")
            run = cell.paragraphs[0].add_run(htxt)
            run.bold = True
            run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        for row in rows:
            cells = t.add_row().cells
            for i, v in enumerate(row):
                cells[i].text = v
        self.d.add_paragraph()


def build():
    D = Doc()
    title = D.d.add_heading("Cost Architect: AI Accelerator Setup Guide", 0)
    title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    D.p("Rebuild every Cost Architect component that lives in the AI Accelerator (VNA DEV).", italic=True)

    D.callout(
        "Menu and button names below describe the Accelerator's concepts (Persona Studio, Data Products, Skills, "
        "A2A endpoints). Exact labels on the VNA DEV site may differ; where a step says 'open X', use the closest "
        "match. Everything in grey boxes is exact copy/paste content and does not depend on labels."
    )

    D.h("1. What lives in the Accelerator", 1)
    D.p(
        "The Cost Architect system has two halves. The Gateway (Cloudflare Worker + Pages form) lives outside the "
        "Accelerator and is already built. The Accelerator hosts the four items below, which the Gateway reaches "
        "over A2A."
    )
    D.table(
        ["#", "Component", "Type", "What it does"],
        [
            ["1", "Archetype Library", "Data Product", "The fitted usage-distribution YAML files (archetypes/*.yaml) from the cost-architect repo."],
            ["2", "Model Profile", "Data Product", "Per-model facts (context window, caching, reasoning) from model_profiles/*.yaml."],
            ["3", "cost-architect-simulate", "Skill + script", "Runs the real Monte Carlo engine and returns the report JSON."],
            ["4", "Cost Architect", "Persona (A2A)", "Receives an estimate request, runs the skill, returns the report as strict JSON."],
            ["5", "Calibration Judge", "Persona (A2A)", "Grades the report and returns an approval gate."],
        ],
    )
    D.p("Retired: the old 'Token Estimator [Task, Project, Org]' Orchestration. Do not rebuild it; the Gateway replaces it.")

    D.h("Setup order", 2)
    D.p("Each step depends on the one before it. Verify before moving on.")
    D.steps(
        [
            "Prerequisites and bundle build (section 2)",
            "Data Products: Archetype Library and Model Profile (section 3)",
            "Skill: cost-architect-simulate (section 4)",
            "Persona: Cost Architect (section 5)",
            "Persona: Calibration Judge (section 6)",
            "Publish both personas as A2A endpoints and collect URLs and tokens (section 7)",
            "Wire the Gateway secrets (section 8)",
            "End-to-end test (section 9)",
        ]
    )

    D.h("2. Prerequisites", 1)
    D.bullets(
        [
            "Access to the VNA DEV Accelerator with rights to create Personas, Skills and Data Products (Persona Studio may be behind a feature flag; ask your Accelerator admin if you cannot see it).",
            "Read access for the Accelerator to the cost-architect GitHub repo (a deploy key or token with read-only Contents permission if the repo is private).",
            "A checkout of the cost-architect repo with Python 3.11+ and its virtualenv, to build the skill bundle.",
            "Wrangler access to the cost-architect-gateway Worker to set secrets (section 8).",
        ]
    )
    D.p("Build the skill bundle from the repo root:", bold=True)
    D.code(
        "cd ~/projects/cost-architect\n.venv/bin/python scripts/build_skill_bundle.py\n# -> dist/cost-architect-simulate.zip  (engine + archetypes + model profiles + run_estimate.py + SKILL.md)",
        "Terminal",
    )
    D.p("Verified locally: the bundle runs standalone, produces a schema-valid report, and 10,000 trials take about 1.3 seconds.")

    D.h("3. Data Products", 1)
    D.h("3.1 Archetype Library", 2)
    D.steps(
        [
            "Open Data Products and choose to add a new product from a GitHub repository.",
            "Repository: the cost-architect repo. Branch: main. Path/folder: archetypes/. File pattern: *.yaml.",
            "Set the name and description from the grey box below.",
            "Enable automatic re-crawl / sync on change. The nightly refit commits to archetypes/ at 07:00 UTC, so the product must pick up commits on its own. If auto-sync is not available, schedule a daily re-index at 07:30 UTC or later.",
            "Make the product readable by MCP / personas, and grant it to the Cost Architect persona (done again in section 5).",
        ]
    )
    D.code(
        "Name:        Archetype Library\nDescription: Fitted token-usage archetypes (YAML) for the Cost Architect Monte Carlo engine. One file per archetype: chat_qa_light, doc_extraction_batch, agentic_coding_medium_repo, agentic_coding_large_repo. Each file records provenance (seeded or fitted), sample_size, and the fitted distributions.",
        "Name and description",
    )
    D.p("Verify: the product lists 4 files, and opening chat_qa_light.yaml shows a provenance field. After the next nightly refit, confirm the file's content version changed.")

    D.h("3.2 Model Profile", 2)
    D.steps(
        [
            "Add a second product from the same repo. Folder: model_profiles/. Pattern: *.yaml.",
            "Use the name and description below. Same sync and persona-access settings as 3.1.",
        ]
    )
    D.code(
        "Name:        Model Profile\nDescription: Per-model facts used by the Cost Architect engine: context window, long-context threshold, reasoning behavior, and caching characteristics. One file per model plus _families.yaml.",
        "Name and description",
    )
    D.p("Verify: about 11 model files plus _families.yaml are listed (claude-sonnet-4, claude-opus-4, claude-haiku-4-5, and so on).")
    D.callout(
        "Open decision: if the Accelerator cannot crawl a private repo, use the fallback. The skill bundle already "
        "contains the same archetypes and model profiles, so the system still works; it just will not see nightly "
        "refits until you rebuild and re-upload the bundle (section 4)."
    )

    D.h("4. Skill: cost-architect-simulate", 1)
    D.steps(
        [
            "Open Skills and add a new skill by uploading dist/cost-architect-simulate.zip (it contains SKILL.md, run_estimate.py, engine/, archetypes/, model_profiles/).",
            "If the form asks for the entry script, enter run_estimate.py. It reads JSON on stdin and writes JSON on stdout.",
            "Run the sandbox smoke test below BEFORE continuing. It confirms numpy and pyyaml are installed and the timeout is long enough.",
        ]
    )
    D.code(SKILL_TEST, "Smoke-test input (stdin)")
    D.p("Expected: a JSON report with estimate_id, assumptions, provenance, rollup.by_model.claude-sonnet-4.percentiles, limitations. Also try:")
    D.code('{"action":"catalog"}', "Catalog input")
    D.p("Expected: the four archetypes with provenance, sample_size and routing_assumption, plus the list of model ids.")
    D.table(
        ["Symptom", "Meaning", "Fix"],
        [
            ["ModuleNotFoundError: numpy or yaml", "Sandbox lacks the packages.", "Ask the Accelerator admin to add numpy and pyyaml to the sandbox image; otherwise use fallback B below."],
            ["Timeout at 10,000 trials", "Sandbox limit too short.", "Use trials 2000 (the persona prompt already does) or raise the limit."],
            ['{"error":"unknown model ..."}', "Model has no profile.", "Expected for unknown ids; the persona picks the nearest profile."],
        ],
    )
    D.p("Fallbacks if the sandbox cannot run Python with numpy:", bold=True)
    D.bullets(
        [
            "A. Run the engine on a small HTTP host (for example a Cloudflare Container or an Azure Function) and have the skill script call it.",
            "B. Ship precomputed reports for standard scenarios. Least flexible; use only to unblock testing.",
        ]
    )

    D.h("5. Persona: Cost Architect", 1)
    D.steps(
        [
            "Open Persona Studio and create a new persona named Cost Architect.",
            "Description: Estimates AI token usage by running a Monte Carlo simulation and returns a strict JSON report.",
            "Paste the system prompt below.",
            "Attach the skill cost-architect-simulate, and the data products Archetype Library and Model Profile.",
            "Model settings: lowest temperature available (0 to 0.2). If there is an option for structured or JSON-only output, enable it. Remove or disable any other tools and skills so the persona cannot wander.",
            "Do not give it greeting text, an intro message, or follow-up suggestions.",
        ]
    )
    D.code(ARCHITECT_PROMPT, "System prompt (paste exactly)")
    D.p("Test in the persona's own chat (no Gateway yet). Paste:")
    D.code(SMOKE_REQUEST, "Test message")
    D.p("Pass criteria: the reply is a single JSON object (no code fence, no prose), has rollup.by_model.claude-sonnet-4.percentiles with all five token classes, and contains no cost or currency field.")

    D.h("6. Persona: Calibration Judge", 1)
    D.steps(
        [
            "Create a second persona named Calibration Judge.",
            "Description: Grades a Cost Architect estimate report and decides whether it can be auto-approved.",
            "Paste the system prompt below. Attach no skills or tools. Optionally attach the Archetype Library so it can check provenance.",
            "Temperature 0 to 0.2.",
        ]
    )
    D.code(JUDGE_PROMPT, "System prompt (paste exactly)")
    D.p(
        "Test: take the Cost Architect's reply from section 5 and send it wrapped like this "
        "(replace the placeholder with the full report):"
    )
    D.code('{"request_type":"grade_estimate","estimate_id":"smoke-001","estimate": <PASTE REPORT JSON HERE> }', "Test message")
    D.p(
        "Pass criteria: JSON only, approval_gate is exactly 'human_review_required' (all archetypes are seeded today, "
        "so more than 40% seeded forces human review). That is the correct, expected result, not a failure. "
        "The Gateway shows it as an amber 'human review' badge; only the literal 'auto_approved' shows green."
    )

    D.h("7. Publish as A2A endpoints", 1)
    D.steps(
        [
            "For each persona, enable the A2A (agent-to-agent) endpoint / publish option.",
            "Copy the base URL. It must serve an agent card at <base>/.well-known/agent.json; open that in a browser or use curl below.",
            "Create an access token for each endpoint (service token or API key). Use separate tokens for the two personas and store them in a password manager.",
            "Confirm the endpoint accepts a JSON-RPC message/send request with a Bearer token.",
        ]
    )
    D.code(
        'curl -s "$BASE/.well-known/agent.json"\n\n'
        'curl -s "$BASE" -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" -d \'{\n'
        '  "jsonrpc":"2.0","id":"1","method":"message/send",\n'
        '  "params":{"message":{"role":"user","messageId":"m1",\n'
        '    "parts":[{"type":"text","text":"{\\"request_type\\":\\"token_estimate\\",\\"estimate_id\\":\\"curl-001\\",\\"description\\":\\"Chat Q&A assistant for 3 people\\",\\"harness\\":\\"accelerator\\",\\"scope\\":\\"project\\",\\"volume\\":{\\"runs_per_day\\":10,\\"active_users\\":3,\\"working_days\\":20},\\"presumed_model\\":null,\\"instruction\\":\\"Return JSON only.\\"}"}]}}}\'',
        "Terminal (set BASE and TOKEN first)",
    )
    D.callout(
        "The Gateway's A2A client assumes this JSON-RPC shape with a text part and Bearer auth. If the Accelerator's "
        "real wire format differs (path, field names, or response nesting), send the agent card and one real "
        "response to the Gateway developer; the fix is confined to worker/src/a2a.ts."
    )

    D.h("8. Wire the Gateway secrets", 1)
    D.p("Run these from the cost-architect-gateway/worker folder. Wrangler prompts for each value.")
    D.code(
        "npx wrangler secret put COST_ARCHITECT_AGENT_BASE_URL\n"
        "npx wrangler secret put COST_ARCHITECT_AGENT_TOKEN\n"
        "npx wrangler secret put CALIBRATION_JUDGE_AGENT_BASE_URL\n"
        "npx wrangler secret put CALIBRATION_JUDGE_AGENT_TOKEN\n"
        "npx wrangler deploy",
        "Terminal",
    )
    D.p("For local development, put the same four names in worker/.dev.vars (never commit this file).")

    D.h("9. End-to-end test", 1)
    D.steps(
        [
            "Open the Pages form. Enter: description 'Agentic coding assistant for a 4-person team on a 2,000-file TypeScript repo', harness VS Code, scope Project, 6 runs per day, 4 users, 20 working days, model claude-sonnet-4.",
            "Submit. Within a minute the page should show the P50/P80/P95 table per token class.",
            "The Judge badge should read amber / human review required.",
            "If it fails, find the step in the table below.",
        ]
    )
    D.table(
        ["Symptom", "Likely cause", "Fix"],
        [
            ["[Response interrupted] from the persona", "The persona tried a tool call or long structured output and the harness cut it off. Seen earlier in Conference Room chats.", "Run it through the A2A endpoint, not Conference Room. Lower temperature, remove extra tools, keep the output contract. Test the skill alone (section 4)."],
            ["Gateway: report failed validation", "Persona added prose, a code fence, or a currency field.", "Re-check the 'OUTPUT CONTRACT' block of the prompt; confirm no cost fields."],
            ["Gateway: unknown gate / grey badge", "Judge returned an approval_gate value other than the three allowed.", "Re-paste the Judge prompt; the value must be exactly auto_approved, human_review_required or rejected."],
            ["401 or 403 from A2A", "Wrong or expired token.", "Reissue token; re-run wrangler secret put."],
            ["Numbers ignore nightly refit", "Data Product not re-crawled, or the skill bundle is stale.", "Trigger a re-index; rebuild and re-upload the bundle."],
        ],
    )

    D.h("10. Keeping it current", 1)
    D.bullets(
        [
            "Nightly refit (GitHub Actions, 07:00 UTC) updates archetypes/. The Data Product picks it up; the skill's bundled copy does not unless the persona passes archetype_yaml from the Data Product.",
            "After changing the engine or adding a model profile, rebuild with scripts/build_skill_bundle.py and re-upload the skill.",
            "If you change the report schema, update the Cost Architect prompt and the Gateway validator together.",
        ]
    )

    D.h("Unverified assumptions", 1)
    D.bullets(
        [
            "Accelerator menu labels and exact form fields.",
            "That the script sandbox has numpy and pyyaml and allows a ~2 second run.",
            "That Data Products can crawl the private repo and auto-refresh.",
            "The Accelerator's A2A wire format.",
            "That the Cost Architect persona behaves reliably when invoked over A2A rather than Conference Room (the earlier failure cause was not confirmed).",
        ]
    )
    D.d.save(OUT)
    print(OUT)


if __name__ == "__main__":
    build()

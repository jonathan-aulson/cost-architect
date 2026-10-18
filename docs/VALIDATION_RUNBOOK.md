# Cost Architect: testing and validation runbook

Last run: 2026-10-18. Part A records what has already been verified
automatically. Part B lists only the steps that need a human: a browser
sign-in, an admin grant, a decision, or a UI that cannot be scripted.

Every command block says which folder to run it from. All paths assume WSL
(`~` = `/home/jonathan-aulson`).

---

## Part A. Already verified (no action needed)

| # | Check | Result |
|---|---|---|
| A1 | Python suite (`cost-architect`) | 165 passed |
| A2 | Worker typecheck and suite (`cost-architect-gateway/worker`) | tsc clean, 102 passed |
| A3 | Harvester typecheck and suite (`cost-architect-gateway/harvester`) | tsc clean, 8 passed |
| A4 | Engine CLI end to end, report validated against `schemas/estimate_report.schema.json` | valid |
| A5 | Skill bundle built (`dist/cost-architect-simulate.zip`) and run from the unzipped bundle: catalog, estimate, error path | estimate schema-valid, unknown archetype returns JSON error, exit 2 |
| A6 | Accelerator packet and setup guide rebuilt (`dist/`) | 60-file packet |
| A7 | Refit on synthetic telemetry | 1 archetype calibrated, `provenance: calibrated` |
| A8 | Work-context sidecar CLI (`telemetry/context.py`) | JSONL to CSV OK |
| A9 | Worker under `wrangler dev`: 401 without admin token, 400 bad JSON, 200 CORS preflight, 502 with unreachable A2A | all as designed |
| A10 | GitHub Actions `Nightly archetype refit` dispatched on latest `main` | success |
| A11 | Your `az login` (jonathan.aulson@vnatexas.org) can query App Insights | yes, Monitoring Reader works |
| A12 | Located the Copilot telemetry: `vna-mow2-appi-aiorch-dev`, application id `01a7655a-29df-4ed8-ade7-f37db78276ec`, `cloud_RoleName = copilot-chat` | 88k GenAI spans / 30 days |
| A13 | `worker/README.md` section 7a (token fields) and 7b (marker field) run live | passed after fixes below |
| A14 | Real harvester dry run against live data (P30D) | 23,923 rows, 0 null-token rows, 78% tagged, 510 tagged runs (median 21 turns) |
| A15 | Refit on that live CSV with a temporary map `mow2 -> agentic_coding_large_repo` | calibrated from 509 runs |

Defects found by this validation and already fixed and pushed:

| Repo / commit | Defect | Impact if shipped |
|---|---|---|
| gateway `87041f7` | GitHub API calls sent no `User-Agent`; GitHub returns 403 | Nightly Copilot harvest and every CSV commit would fail |
| gateway `41e20ce` | KQL kept tool and hook spans (78% of rows, no tokens) | Runs padded with empty turns, turns-per-run inflated |
| gateway `41e20ce` | Run keyed on `gen_ai.conversation.id`, which spans a whole multi-day chat session | Calibrated turns-per-run in the hundreds |
| gateway `41e20ce` | `[TRACE_META]` read only from output messages, and only on the row it appeared on | 98.7% of rows untagged; 89% of tagged runs lost |
| gateway (latest) | Copilot metrics URL hard-coded to `api.github.com` | VNA's GHE.com org unreachable; now `GITHUB_COPILOT_API_BASE` |

---

## Part B. Steps that need you

Do them in order. Each step ends with a **Pass when** line.

### B1. Decide the project-to-archetype map (decision)

Live telemetry carries two project tags: `mow2` (509 runs) and
`integration-factory-demo` (1 run). `archetype_map.yaml` is empty, so the
nightly refit calibrates nothing. The four archetypes are
`agentic_coding_large_repo`, `agentic_coding_medium_repo`, `chat_qa_light`,
`doc_extraction_batch`.

Prompt to give Copilot CLI (in `~/projects/cost-architect`):

```text
Map telemetry project "mow2" to archetype agentic_coding_large_repo in
archetype_map.yaml (leave integration-factory-demo unmapped), run the refit
dry run against the live harvester CSV, then commit and push.
```

Or do it by hand:

```bash
cd ~/projects/cost-architect
cat > archetype_map.yaml <<'EOF'
version: 1
projects:
  mow2: agentic_coding_large_repo
EOF
git add archetype_map.yaml && git commit -m "Map mow2 telemetry to agentic_coding_large_repo" && git push
```

**Pass when** the commit is on `origin/main`.

### B2. Approve where live telemetry is stored (decision)

The harvester commits CSVs into `jonathan-aulson/cost-architect`, a private
repo under your personal GitHub account. The CSV holds run ids, model ids,
project tags and token counts only (no prompt or code text), but it is VNA
operational data. Confirm with Anton or Andrew that this location is
acceptable, or move the repo into an approved org first:

```bash
# Optional: transfer the repo (run from anywhere). Then update the remote.
gh repo transfer jonathan-aulson/cost-architect <approved-org>
cd ~/projects/cost-architect && git remote set-url origin https://github.com/<approved-org>/cost-architect.git
```

**Pass when** you have a yes in writing (Teams/email) for the final location.

### B3. First real harvest commit

From `~/projects/cost-architect-gateway/harvester`:

```bash
cd ~/projects/cost-architect-gateway/harvester
az account show --query user.name -o tsv          # expect jonathan.aulson@vnatexas.org
export APPINSIGHTS_APP_ID=01a7655a-29df-4ed8-ade7-f37db78276ec
export GITHUB_TELEMETRY_REPO=jonathan-aulson/cost-architect   # change if moved in B2
export GITHUB_TELEMETRY_BRANCH=main
export GITHUB_REPO_TOKEN="$(gh auth token -h github.com -u jonathan-aulson)"
npm run harvest -- --timespan P30D
unset GITHUB_REPO_TOKEN
```

The `gh` token is fine for this first run. For the unattended schedule (B9),
create a fine-grained PAT limited to this one repo with
`Contents: Read and write`, and record its expiry (decision D5 in
`worker/README.md`).

**Pass when** it prints `Harvested N rows -> telemetry/appinsights_...csv`
and exits 0. Exit 3 means no rows in the window; rerun with `--timespan P30D`.

### B4. Refit on GitHub and check the calibrated archetype

From `~/projects/cost-architect`:

```bash
cd ~/projects/cost-architect
export GH_TOKEN="$(gh auth token -h github.com -u jonathan-aulson)"
gh workflow run "Nightly archetype refit" --ref main
sleep 10 && gh run watch "$(gh run list -w nightly-refit.yml -L 1 --json databaseId -q '.[0].databaseId')"
git pull
grep -E "provenance|sample_size" archetypes/agentic_coding_large_repo.yaml
unset GH_TOKEN
```

**Pass when** the run succeeds and the file shows `provenance: calibrated`
with `sample_size` around 500.

Sanity check the numbers before trusting them. On 2026-10-18 the calibrated
archetype estimated, for 4 users x 6 runs/day x 20 days on
`claude-sonnet-4`, P50 output of about 0.9M tokens, compared with 11M from
the seeded placeholder. If that does not match your sense of the team's
usage, stop and say so (known risk: sub-agent calls share their parent's
`operation_Id`, which widens the fitted spread).

```bash
cd ~/projects/cost-architect
.venv/bin/python -m engine.cli --task archetypes/agentic_coding_large_repo.yaml=claude-sonnet-4 \
  --runs-per-day 6 --active-users 4 --working-days 20 --trials 2000 --seed 42 --out /tmp/estimate.json
.venv/bin/python -c "import json; p=json.load(open('/tmp/estimate.json'))['rollup']['by_model']['claude-sonnet-4']['percentiles']; [print(k, {q: f'{v/1e6:.1f}M' for q, v in d.items()}) for k, d in p.items()]"
```

### B5. Accelerator setup (personas, skill, data products)

This is the Accelerator chat-driven build from the packet. Files are in
`~/projects/cost-architect/dist/` (Windows path:
`\\wsl$\Ubuntu\home\jonathan-aulson\projects\cost-architect\dist\`).

1. Open the VNA DEV AI Accelerator chat.
2. Attach `cost-architect-accelerator-packet.zip`.
3. Paste the full contents of `dist/MASTER_PROMPT.md` as the message.
4. Do every item in the gap report it returns. The step-by-step detail for
   each is in `Cost_Architect_Accelerator_Setup.docx` (repo root).
5. Run the packet's tests in order: `tests/verify_data_products.md`,
   `verify_skill.md`, `verify_cost_architect.md`,
   `verify_calibration_judge.md`, `verify_a2a.md`.

Then send the Cost Architect persona this prompt to check the skill runs the
real engine:

```text
Run the cost-architect-simulate skill with exactly this input and return the
report JSON unchanged:
{"estimate_id":"val-001","tasks":[{"archetype":"agentic_coding_large_repo","model_id":"claude-sonnet-4"}],"runs_per_day":6,"active_users":4,"working_days":20,"trials":2000,"seed":42}
```

**Pass when** the returned `rollup.by_model.claude-sonnet-4.percentiles`
matches, to the token, the output of this local run of the bundled skill
(same seed, same archetype file):

```bash
cd ~/projects/cost-architect/dist/cost-architect-simulate
echo '{"estimate_id":"val-001","tasks":[{"archetype":"agentic_coding_large_repo","model_id":"claude-sonnet-4"}],"runs_per_day":6,"active_users":4,"working_days":20,"trials":2000,"seed":42}' \
  | ~/projects/cost-architect/.venv/bin/python run_estimate.py \
  | ~/projects/cost-architect/.venv/bin/python -c "import json,sys; print(json.dumps(json.load(sys.stdin)['rollup']['by_model']['claude-sonnet-4']['percentiles'], indent=1))"
```

A mismatch means the persona computed numbers itself instead of running the
skill. If you rebuilt archetypes in B4, rebuild the bundle first
(`.venv/bin/python scripts/build_skill_bundle.py`) and re-upload it.

Write down, for B7: both personas' A2A base URLs and tokens.

### B6. Cloudflare sign-in

Interactive, so it has to be you. From `~/projects/cost-architect-gateway/worker`:

```bash
cd ~/projects/cost-architect-gateway/worker
npx wrangler login
npx wrangler whoami
```

**Pass when** `whoami` shows your account. Then tell Copilot CLI:
"wrangler is logged in; continue with B7."

### B7. Configure and deploy the Worker

Edit `wrangler.jsonc` `vars` (from `~/projects/cost-architect-gateway/worker`):

| Var | Value |
|---|---|
| `GITHUB_ORG` | VNA org slug on GHE.com (ask Anton; not visible to this account) |
| `GITHUB_COPILOT_API_BASE` | `https://api.the-visiting-nurse-association-of-texas.ghe.com` |
| `GITHUB_TELEMETRY_REPO` | `jonathan-aulson/cost-architect` (or the B2 location) |
| `ALLOWED_ORIGIN` | the Pages origin from B8, e.g. `https://cost-architect-ui.pages.dev` |

Set secrets. Each command prompts for the value; paste it and press Enter:

```bash
cd ~/projects/cost-architect-gateway/worker
npx wrangler secret put COST_ARCHITECT_AGENT_BASE_URL
npx wrangler secret put COST_ARCHITECT_AGENT_TOKEN
npx wrangler secret put CALIBRATION_JUDGE_AGENT_BASE_URL
npx wrangler secret put CALIBRATION_JUDGE_AGENT_TOKEN
npx wrangler secret put GITHUB_REPO_TOKEN          # fine-grained PAT from B3
npx wrangler secret put GITHUB_COPILOT_TOKEN       # VNA org admin token: read:org + Copilot metrics read
openssl rand -hex 32 | tee /dev/tty | npx wrangler secret put HARVEST_ADMIN_TOKEN   # save the printed value
npx wrangler secret list
```

`GITHUB_COPILOT_TOKEN` must come from a VNA GHE.com org owner (or a GitHub
App on that org). Skip it for now if you don't have one; only the coarse
Copilot org-metrics source is affected, and `/api/harvest` will show it as a
`copilot` error.

Deploy (tests gate it):

```bash
cd ~/projects/cost-architect-gateway/worker
npm test && npx tsc --noEmit && npx wrangler deploy
```

**Pass when** deploy prints the Worker URL. Save it:

```bash
export WORKER_URL="https://cost-architect-gateway.<subdomain>.workers.dev"
```

### B8. Deploy the UI

Set `WORKER_BASE_URL` in `~/projects/cost-architect-gateway/ui/config.js`
to `$WORKER_URL`, then:

```bash
cd ~/projects/cost-architect-gateway/worker
npx wrangler pages deploy ../ui --project-name cost-architect-ui
```

If the printed origin differs from `ALLOWED_ORIGIN`, fix `wrangler.jsonc`
and re-run `npx wrangler deploy` from `worker/`.

**Pass when** the Pages URL loads the form.

### B9. Smoke and end-to-end tests

From any folder, with `WORKER_URL` and `HARVEST_ADMIN_TOKEN` exported:

```bash
curl -s -o /dev/null -w "%{http_code}\n" -X POST "$WORKER_URL/api/harvest"            # expect 401
curl -sS -w "\n%{http_code}\n" -X POST "$WORKER_URL/api/harvest" -H "X-Harvest-Admin-Token: $HARVEST_ADMIN_TOKEN"
curl -sS -w "\n%{http_code}\n" -X POST "$WORKER_URL/api/estimate" -H "Content-Type: application/json" -d '{
  "description": "Agentic coding agent implementing a user story in the MOW 2.0 monorepo: backend API change, tests, PR review, about 20 turns",
  "harness": "accelerator", "scope": "project",
  "runsPerDay": 6, "activeUsers": 4, "workingDays": 20,
  "presumedModel": "claude-sonnet-4"
}'
```

| Call | Pass |
|---|---|
| harvest, no header | `401` |
| harvest, with header | `200` (`committed` lists a CSV) or `502` naming only `copilot` if B7 skipped the Copilot token |
| estimate | `200` with `estimateId`, `costArchitectResponse`, `judgeResponse`, `approvalGate` |

`approvalGate: "unknown"` on the first call is expected until the Judge's
verdict vocabulary is confirmed; capture the response and send it to
Copilot CLI with: "Here is the first live /api/estimate response; align the
approval gate with the Judge's actual verdict values."

Then in a browser, open the Pages URL and submit the same values. **Pass
when** the report renders P50/P80/P95, assumptions and Judge notes, with no
CORS error in the browser console.

### B10. Turn on identity capture for account-mismatch detection

`user.name` is absent from today's spans, so Allata-vs-VNA seat use cannot
be seen yet. Each developer adds this to VS Code user `settings.json`
(Ctrl+Shift+P, "Preferences: Open User Settings (JSON)"), keeping the
existing OTel export settings. Confirm the exact name by searching
"copilot otel" in the Settings UI; it can also be pushed as an enterprise
managed setting.

```json
"github.copilot.chat.otel.captureIdentity": true
```

Pass check, run by Copilot CLI or in the App Insights Logs blade the next day:

```kusto
dependencies
| where timestamp > ago(1d) and cloud_RoleName == "copilot-chat"
| where isnotempty(tostring(customDimensions["gen_ai.usage.input_tokens"]))
| summarize spans = count() by user = tostring(customDimensions["user.name"])
```

**Pass when** `user` is populated for each developer.

### B11. Schedule the App Insights harvest

The Worker cron only pulls GitHub Copilot org metrics. Until a Function App
exists, run the harvester daily from WSL. The repo token must be the
fine-grained PAT from B3, kept in a file only you can read:

```bash
mkdir -p ~/.config/cost-architect && chmod 700 ~/.config/cost-architect
cat > ~/.config/cost-architect/harvest.env <<'EOF'
APPINSIGHTS_APP_ID=01a7655a-29df-4ed8-ade7-f37db78276ec
GITHUB_TELEMETRY_REPO=jonathan-aulson/cost-architect
GITHUB_TELEMETRY_BRANCH=main
GITHUB_REPO_TOKEN=<paste fine-grained PAT>
EOF
chmod 600 ~/.config/cost-architect/harvest.env
( crontab -l 2>/dev/null; echo '0 5 * * * cd ~/projects/cost-architect-gateway/harvester && set -a && . ~/.config/cost-architect/harvest.env && set +a && npm run -s harvest >> ~/.config/cost-architect/harvest.log 2>&1' ) | crontab -
```

This only runs while WSL is up and your `az login` session is valid. Moving
it to an Azure Function App with a managed identity (Anton's plan) removes
both limits.

**Pass when** `~/.config/cost-architect/harvest.log` shows a new
`Harvested N rows` line the next morning and the 07:00 UTC refit succeeds.

---

## Sign-off checklist

- [ ] B1 map committed
- [ ] B2 storage location approved
- [ ] B3 first CSV committed
- [ ] B4 archetype `calibrated`, numbers reviewed
- [ ] B5 persona output matches local skill run exactly
- [ ] B7 Worker deployed, secrets listed
- [ ] B8 UI live, no CORS errors
- [ ] B9 `/api/estimate` 200 from curl and browser
- [ ] B10 `user.name` populated
- [ ] B11 daily harvest running

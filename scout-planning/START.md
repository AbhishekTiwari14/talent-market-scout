# Talent Market Scout · 18-hour Codex playbook

**Private working notes for Abhishek.** The application is still to be built. The plan assumes Windows, VS Code, the Codex extension, three six-hour blocks and Adzuna plus Gemini free tiers. Use the actual receipt timestamp to set your submission deadline. If the time remaining is shorter, cut optional work first.

## Start here

1. Register for [Adzuna API access](https://developer.adzuna.com/signup) and verify a Gemini key in [Google AI Studio](https://aistudio.google.com/). Do not include any secret values in a chat, screenshot or tracked file. Keep the assessment PDF outside the project.
2. Confirm Python 3.12, Git, uv and VS Code are available. Create an empty GitHub repo called **talent-market-scout** in your own account. The submission must be public. Leave GitHub's automatic README, license and gitignore options unchecked for an empty remote. Verify your identity and URL before the first push. If you already have a repo, use its existing history and branch.
3. Example Windows PowerShell setup for a fresh repo. Substitute your GitHub username. If you already cloned it, open the existing project instead.

```powershell
Set-Location "$HOME\Desktop"
git clone https://github.com/YOUR_USERNAME/talent-market-scout.git
Set-Location .\talent-market-scout
Add-Content -LiteralPath .git\info\exclude -Value @("", "/scout-planning/", "/.agents/skills/scout-*/", "/AGENTS.md")
git remote -v
code .
```

4. Extract the ZIP **once** into the project root. The file path should be `talent-market-scout/scout-planning/START.md`. Run `git check-ignore -v scout-planning/START.md`. Keep the planning directory and project-local Codex instructions private. The final README and code must stand alone without them. Never put the PDF here.
5. Choose the indicated model and effort, use Standard speed, and start a fresh Codex chat in the repo. Paste the kickoff prompt below. After P0, paste only one launch line per chat. Each phase has its own implementation prompt, automated tests, manual check, target commit and push instruction. A blocked push remains pending until verified.

The ZIP includes the contracts in reading order inside `contracts/`. They form the design reference. The `workflows/` notes are specifications for five project-local skills that Codex creates in P0. They are not installed yet. Restart the Codex session after P0 if the new skills are missing from the picker.

### First prompt

```text
Read scout-planning/phases/P0.md and scout-planning/workflows/scout-ship.md only. Execute P0 in this repository. Keep the planning directory private and follow the P0 test and publishing gates. Stop before P1. Report the outcome, commit SHA, remote verification and any manual action that genuinely remains.
```

## Schedule and model choice

| Day | Phase | Time | Codex model | Effort | Completion evidence |
|---|---|---:|---|---|---|
| 1 | P0 · Reproducible setup | 45 min | GPT-6 Luna | High | Locked environment, offline CI, safe repo |
| 1 | P1 · Real integrations | 90 min | GPT-6.2 Sol | Medium | Real model-selected search and schema probes |
| 1 | P2 · Intake and resume | 120 min | GPT-6.2 Sol | Medium | Two real graph routes and restart proof |
| 1 | P3 · Search rounds | 105 min | GPT-6.2 Sol | Medium | CLI fetches, deduplicates and bounds retries |
| 2 | P4 · Batched extraction | 120 min | GPT-6.2 Sol | Medium | 201+ rows and relevance-based stop decision |
| 2 | P5 · Evidence and math | 120 min | GPT-6.2 Sol | Medium | Exact salary and skill fixture results |
| 2 | P6 · Brief and resilience | 120 min | GPT-6.2 Sol | Medium | Validated exports for clear and sparse cases |
| 3 | P7 · Demo interface | 90 min | GPT-6 Luna | High | Streamlit start, pause, resume, inspect and download |
| 3 | P8 · Live evaluation | 90 min | GPT-6.2 Sol | Medium | Two real samples, audit and clean-clone test |
| 3 | P9 · Release and rehearsal | 120 min | GPT-6 Luna | High | README, one page, public links and 2–3 minute recording |
| 3 | Reserve | 60 min | Only if needed | — | Failures, upload and submission |
| | **Total** | **18 h** | | | **17 h planned + 1 h reserve** |

These are recommended starting points, conditional on your model selector. Use Sol Light/Low for mechanical work if Luna is unavailable. Escalate one reproducible graph, race or arithmetic bug to Sol High only after a failed focused fix. Give it the failing test, expected result and small diff. Return to the original tier afterwards. Skip Max, Ultra, parallel coding agents and repeated full-project reviews by default. Actual usage depends on context size, model availability and retries. The application's runtime model is separate from Codex.

### Launch lines after P0

Use one line at a time. Each referenced card names any additional contract it needs. If local skills are unavailable, read the corresponding workflow note directly.

```text
P1  $scout-search $scout-ship Execute only scout-planning/phases/P1.md.
P2  $scout-graph $scout-ship Execute only scout-planning/phases/P2.md.
P3  $scout-search $scout-graph $scout-ship Execute only scout-planning/phases/P3.md.
P4  $scout-evidence $scout-graph $scout-ship Execute only scout-planning/phases/P4.md.
P5  $scout-evidence $scout-ship Execute only scout-planning/phases/P5.md.
P6  $scout-evidence $scout-ship Execute only scout-planning/phases/P6.md.
P7  $scout-graph $scout-ship Execute only scout-planning/phases/P7.md.
P8  $scout-release $scout-ship Execute only scout-planning/phases/P8.md.
P9  $scout-release $scout-ship Execute only scout-planning/phases/P9.md.
```

**If a human check is pending**, finish the indicated action and report the real outcome. Use this follow-up in the same chat.

```text
My manual check showed [what I observed]. Compare it to the card. If it fails, isolate the cause and add a regression test. If all gates pass, use $scout-ship to commit, push and verify this phase only. Do not start the next phase.
```

### Scope cuts

- **Hour 6** must show an actual model-selected jobs call and a correct pause. If behind, skip plan approval and use a session checkpointer if necessary. State its limitations.
- **Hour 12** must show a full, auditable CLI brief. If behind, skip Streamlit and spend P7 on the core. Keep batching even if execution is sequential.
- **Hour 15** must leave enough time for real samples, the one-page write-up and the recording. Stop adding features. Record the required code and graph walkthrough even if you skip a product demo.
- **Never trade away** the real jobs API, model tool selection, conditional edges, same-thread resume, valid outputs, two samples, public repository, README, one-page write-up or recording. Defer deployment and preference memory.

### Context budget

The root instructions contain only recurring rules. Each local workflow describes how to work, and the phase card says what to build. Keep decisions and handoffs under ten lines per phase. Read the current failing test and the relevant code before pulling in more documents. Use local, sanitized fixtures by default. Never print .env or entire provider payloads. If a check is blocked, record the precise gap and continue independent work.

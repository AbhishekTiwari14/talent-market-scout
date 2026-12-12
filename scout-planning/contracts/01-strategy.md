## 1. What to optimize

A customer success manager (CSM) must be able to answer “Which title and pay range should we advertise, what evidence supports them, and where should we be cautious?” The strongest demonstration is to open a claim, inspect its contributing postings, and explain what was excluded. A second demonstration should use a completely new role.

The PDF labels this an AI Enablement Intern assessment. The requested engineering work is a three-day, individual Talent Market Scout project. Use the exercise name in the repository and confirm the recruiting title separately if necessary. Count the deadline from receipt. The schedule allocates your 18 available hours across three six-hour blocks.

| Weight | Reviewer's question | Proof we should show |
|---|---|---|
| 25% graph and state | Where are the decisions? | Generated graph, small typed state, clear and sparse traces, two real conditional routes |
| 20% human review and robustness | Can it resume safely and fail honestly? | One thread across pauses, restart test, empty data and API outage demonstrated separately |
| 20% output | Can I defend a claim? | Per-insight counts, denominators, evidence IDs, explicit pay exclusions, matched exports |
| 15% prompts and schemas | What prevents plausible nonsense? | Small schemas, constrained decisions, evidence spans, one repair, negative tests |
| 10% engineering and README | Can I run it from scratch? | Locked dependencies, simple commands, offline CI, clean clone, known limitations |
| 5% extras | What improves the workflow? | Web form, Send batches, repair, optional editable plan if time permits |
| 5% write-up | Can the candidate explain trade-offs? | One page grounded in actual results and one observed failure |

**Priority.** Secure the first 80 points of rubric coverage before spending time on visual polish. The reviewer determines the marks. The live interview is the acceptance test. Every implementation choice should be explainable in 30 seconds.

### Proposed stack

| Area | Decision | Why and what could change it |
|---|---|---|
| Runtime | Python 3.12, uv, pyproject.toml, committed uv.lock | One environment for Windows development, CI and demo. Pin versions that pass the real probe. |
| Agent | LangGraph StateGraph, TypedDict, Pydantic v2 at boundaries, LangChain @tool | The graph owns branching. The model interprets intent and chooses search arguments. Python verifies and counts. |
| Persistence | SQLite via langgraph-checkpoint-sqlite for local runs, InMemorySaver for fast tests | Restartable pause with one local process. A session-only saver is the first fallback if integration stalls. |
| Jobs | Adzuna search endpoint over HTTPX, small provider adapter | Recommended in the brief. Probe India and US coverage, salary units and description quality on day one. Never call salary analytics endpoints. |
| LLM | Start with Gemini 3.5 Flash-Lite via langchain-google-genai, model ID in configuration | One inexpensive model to evaluate. Require tool-call and typed-output probes. Upgrade only failing tasks after evaluating errors. |
| Interface | CLI first, then one Streamlit page reusing the same runner | Keeps the demo usable if frontend state breaks. No separate frontend service required. |
| Quality | pytest, HTTPX MockTransport, stub chat responses, Ruff, mypy and GitHub Actions | Offline pull and push checks. Live calls stay explicit, small and outside CI. |

Avoid a vector store, a second agent, a custom orchestrator, long-term memory, a separate backend service and a deployment pipeline until the mandatory submission is complete. They add little evidence for this task. Optional deployment needs a cost cap, request limits, error redaction, session isolation and a review of provider permissions. Never expose a privileged resume ID as authorization.

### Day-one feasibility gate

1. Use a fresh local folder. Keep the confidential PDF and planning documents outside the public repository. Put ADZUNA_APP_ID, ADZUNA_APP_KEY, GOOGLE_API_KEY and SCOUT_MODEL in a local ignored .env. Never paste keys into prompts. Confirm availability of gemini-3.5-flash-lite in your project. Never reuse a prior project's .env wholesale.
2. Prove a real bound model call chooses valid arguments and the tool executes against Adzuna. Inspect a small Indian and US result set. For Bangalore compare Bengaluru if results are thin. Record country, request scope, counts, snippet completeness, predicted flag types, unit evidence, errors, latency and sanitized model usage. No credential-bearing URLs or raw responses in logs.
3. Prove the same model can generate one typed analysis result and one typed narrative plan in separate calls. Check malformed output handling. Inspect whether the search returned relevant rows, even on HTTP 200.
4. If one market is empty, verify parameters and country support, then choose a supported clear sample transparently. If access fails altogether, keep the adapter narrow and select another permitted real jobs search API after a live check. Never present test fixtures as a real market. An LLM provider change cannot repair an empty jobs feed.
5. Register at [Adzuna](https://developer.adzuna.com/signup) and use [AI Studio](https://aistudio.google.com/) for Gemini access. Verify quotas and data use before processing real inputs. The evaluation should use public job information and generic role requests only. No candidate data, company confidential details or third-party tracing by default.

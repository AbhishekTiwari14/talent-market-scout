## 5. Performance and reliability plan

Measure before adding complexity. The priority order is factual accuracy, successful completion, user-visible speed and spend. Keep a compact local results sheet with model ID, prompt version, date, sample size, expected vs actual, failures, calls, tokens and latency. Publish only measurements you actually made.

| Check | Acceptance target | Method |
|---|---|---|
| Routing | 12 of 12 scripted cases follow the expected route with a stub model | Mix clear, vague, missing, statewide, corrected and repeated vague replies. Also run a small live subset. |
| Relevance | Aim for ≥90% precision and ≥80% recall on a hand-labelled pilot with both classes | Review 20–30 ads across two markets. Label before inspecting predictions. Count uncertain relevant ads as misses. Show raw counts. |
| Skills | No unsupported top skill, no double count | Audit ten rows manually, including aliases and negation. Inspect missed skills separately. |
| Numbers | All asserted numbers reproducible, all evidence keys resolve | Exact fixtures and persisted sample validators. Recompute one claim per sample by hand. |
| Resumption | Zero searches before required input, one execution after a valid resume | Restart from SQLite, replay a stale answer and interleave two independent threads. |
| Batch correctness | Same facts across partitions and completion order | 0, 1, 20, 21, 200, 201 and 237 rows. At 20 per batch, 201 produces 11 batches. Include duplicates, a failed batch and conflicting IDs. |
| Reliability | No unbounded loops, no accidental live tests | Inject timeout, 429, 401, 500, invalid JSON, empty page, malformed LLM response and repeated tool calls. |
| Speed and budget | Aim for a clear 30–50 ad run within 60 seconds excluding human time, subject to quota | Record actual times by node and total. Report each run for a small pilot. Never infer p95 from two runs. |

**Cost discipline.** Use the one structured intake call to propose a plan, a separate tool choice, one extraction call per group of 20 new ads and one short structured brief selection. For 40 unique rows in one search this is five model calls before repairs. Do not resend duplicate postings, full history or the raw corpus to the writer. Use a per-run result map. Freeze test data and use deterministic fakes in CI. Check free-tier requests per minute, per-day limits and data handling in the actual accounts. If throttled, reduce concurrency, trim payloads and defer optional live tests. Never enable paid usage silently.

**Failure boundaries.** Set explicit connect and read timeouts. Retry transient HTTP failures at most twice with bounded backoff, jitter and Retry-After when within the remaining budget. On a long cooldown show a retry time. Avoid stacking SDK and manual retries. Fail fast on auth and invalid request errors. Redact app_id, app_key, headers, query strings, model prompts with sensitive text and checkpoint files. For malformed LLM output retry once with concise validation errors. If extraction remains incomplete, preserve valid rows, label partial coverage and explain what failed. If nothing can be assessed, show an analysis error. Only genuine data scarcity justifies broadening.

**Experiment order.** First measure a plain baseline on fixed examples. Inspect false positives and missing evidence. Change one prompt, rule or batch size at a time and recheck held-out examples. If extraction is slow, compare groups of 10 and 20 on the same permitted inputs. Raise concurrency to two only when quota permits. Keep a change if it improves the measured failure without degrading accuracy. Skip cross-run caches, fallback providers and benchmarks beyond the time box.

### Documentation checked for the plan

- [LangGraph interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts), [graph routing and Send](https://docs.langchain.com/oss/python/langgraph/graph-api) and [persistence](https://docs.langchain.com/oss/python/langgraph/persistence).
- [LangChain Gemini integration](https://docs.langchain.com/oss/python/integrations/chat/google_generative_ai), [Gemini 3.5 Flash-Lite capabilities and pricing](https://aistudio.google.com/docs/models/gemini-3.5-flash-lite).
- [Adzuna search responses](https://developer.adzuna.com/docs/search), [terms and attribution](https://developer.adzuna.com/docs/terms_of_service). Keep this a personal evaluation. Check usage rights separately before commercial use or deployment.
- [Codex model and effort controls](https://developers.openai.com/codex/models/) and [repository skills](https://developers.openai.com/codex/skills/).

This is a design and validation plan. No provider credentials, benchmark results or running application are implied.

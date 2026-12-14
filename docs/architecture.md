# How Talent Market Scout builds a hiring brief

In [Manchester](../samples/ambiguous/brief.md), 12 of 45 matching ads disclosed pay. Eight lacked a verified period, including four with one-sided ranges. Four remained comparable in annual GBP: the median was **£78,750**, with a middle 50% of **£73,125–£93,750**. Because fewer than five strict observations exist, confidence is Low and Scout withholds a starting band.

## Why a graph and deterministic core

A linear LLM chain cannot pause mid-run for missing hiring criteria, resume without replaying prior model calls, or loop conditionally on verified evidence. LangGraph’s `StateGraph` models these branches explicitly: `intake` routes unresolved requests to `prepare_questions` and `await_answer`, while `evaluate_relevance` decides whether verified matching ads meet the target or require another page or query expansion—capped at **at most two search-broadening retries** (Rounds 2–3: equivalent title variants or a 60-day window) within approved scope and budgets.

Probabilistic LLM decisions stay separated from deterministic Python accounting. Gemini proposes structured intent, bounded `search_adzuna` tool arguments, quoted posting spans across parallel `Send` batches, and verified insight keys for narration. Python validates every schema, enforces scope and provider budgets before dispatch, verifies quotes and IDs against untrusted ad text, computes all `Decimal` pay statistics and confidence caps, and runs `verify_brief()` before exporting JSON and Markdown.

## State, pause and resume

Typed `IntakeState` tracks the request, UTC timestamp, clarifications, plan, budgets, search rounds, postings, analysis rows and brief. LangGraph checkpoints this state in SQLite (`runs/intake.sqlite` for CLI, session databases locally, temp directories in public mode). `prepare_questions` saves a `question_id` before `await_answer` calls `interrupt()`, and `IntakeRunner.resume()` holds a SQLite `resume_lock` while validating that ID before invoking `Command(resume=...)`—keeping replay safe across restarts.

## Observed failure and limitations

In the Manchester run, three extraction requests each ended with HTTP 504 after about 28 seconds. The saved search and clarification answer remained intact; a checkpoint copy was manually replayed with Gemini 3.1 Flash Lite, where three extraction calls and one narrative call returned HTTP 200 in 22.984 seconds with no new Adzuna request. This was not an uninterrupted benchmark or automatic recovery; 20 ads remained partially usable, and the timeout cause is unknown.

Five ad records support “Java Software Engineer”, all normalized to one advertiser, and two share identical saved 500-character snippets under different posting IDs with differing location or company labels. Clipped descriptions cannot establish distinct vacancies, independent employers or an actual Java requirement, so “Software Engineer” should be kept unless the hiring team confirms Java. Job ads reflect observed demand in a capped sample rather than candidate supply or time-to-hire.

## What's next

- **Semantic deduplication & title ranking:** Cluster near-duplicate clipped descriptions and weight title candidates by distinct advertisers rather than raw posting count.
- **Extraction reliability & pay coverage:** Improve bounded recovery for transient extraction timeouts and expand safe compensation parsing without sacrificing strict comparability checks.
- **Durable hosted state:** Back the public `PublicLiveLedger` and resumable checkpoints with persistent external storage if scaling beyond single-container ephemeral hosting.

## Compiled graph

Generated locally with `build_graph(lambda _: None, InMemorySaver()).get_graph().draw_mermaid()` (plus dark-mode readable text styling); this does not call Gemini or Adzuna.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	intake(intake)
	prepare_questions(prepare_questions)
	await_answer(await_answer)
	merge_answer(merge_answer)
	prepare_plan(prepare_plan)
	unresolved(unresolved)
	compute_metrics(compute_metrics)
	generate_brief(generate_brief)
	validate_brief(validate_brief)
	prepare_search(prepare_search)
	choose_tool(choose_tool)
	fetch_page(fetch_page)
	deduplicate(deduplicate)
	evaluate_relevance(evaluate_relevance)
	next_page(next_page)
	broaden(broaden)
	summarize_search(summarize_search)
	prepare_analysis(prepare_analysis)
	analyse_batch(analyse_batch)
	validate_analysis(validate_analysis)
	__end__([<p>__end__</p>]):::last
	__start__ -.-> generate_brief;
	__start__ -.-> intake;
	__start__ -.-> prepare_analysis;
	__start__ -.-> prepare_search;
	analyse_batch --> validate_analysis;
	await_answer --> merge_answer;
	broaden --> choose_tool;
	choose_tool -.-> fetch_page;
	choose_tool -.-> summarize_search;
	compute_metrics -.-> __end__;
	compute_metrics -.-> generate_brief;
	deduplicate --> prepare_analysis;
	evaluate_relevance -.-> broaden;
	evaluate_relevance -.-> next_page;
	evaluate_relevance -.-> summarize_search;
	fetch_page -.-> deduplicate;
	fetch_page -.-> summarize_search;
	generate_brief -.-> __end__;
	generate_brief -.-> validate_brief;
	intake -.-> __end__;
	intake -.-> prepare_plan;
	intake -.-> prepare_questions;
	intake -.-> unresolved;
	merge_answer -.-> __end__;
	merge_answer -.-> intake;
	next_page --> fetch_page;
	prepare_analysis -.-> analyse_batch;
	prepare_analysis -.-> validate_analysis;
	prepare_plan -.-> __end__;
	prepare_plan -.-> prepare_search;
	prepare_questions --> await_answer;
	prepare_search -.-> choose_tool;
	prepare_search -.-> summarize_search;
	summarize_search --> compute_metrics;
	validate_analysis -.-> __end__;
	validate_analysis -.-> compute_metrics;
	validate_analysis -.-> evaluate_relevance;
	unresolved --> __end__;
	validate_brief --> __end__;
	classDef default fill:#f2f0ff,stroke:#7049e8,color:#202035,line-height:1.2
	classDef first fill:#f2f0ff,stroke:#7049e8,color:#202035
	classDef last fill:#bfb6fc,stroke:#4c28c2,color:#202035
```

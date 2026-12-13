# How Talent Market Scout builds a hiring brief

In [Manchester](../samples/ambiguous/brief.md), 12 of 45 matching ads disclosed pay. Eight lacked a verified period, including four with one-sided ranges. Four remained comparable in annual GBP: the median was **£78,750**, with a middle 50% of **£73,125–£93,750**. The sample is small, so confidence is Low and Scout withholds a starting band.

## Two graph decisions

The first graph decision is whether the request is clear enough to search. “Engineer, Manchester, United Kingdom” named a city but not a discipline, so Scout saved a clarification ID and paused. The second asks whether verified relevant ads meet the target. If they do not, search can fetch another page or broaden within the approved scope and remaining budget. The graph below comes from the compiled workflow.

Gemini proposes intake fields and search-tool arguments. Python checks them against the request, scope and budgets before Adzuna. After deduplication, LangGraph sends bounded batches to extraction workers. Ads are untrusted. Python verifies each quote and posting ID, then computes metrics. The writer chooses verified fact IDs; deterministic checks validate findings and exports.

## State, pause and resume

Typed state owns the request, time, plan, clarifications, budgets, search history, postings, analysis and brief. LangGraph persists it in local SQLite. The CLI has a default database; each browser session owns a separate checkpoint. Resume locks SQLite and verifies the pending question ID on that thread. Since the interrupt node replays, a prior node saves the question and a later node merges the answer. Checkpoints keep requests and source snippets locally.

## Failure and next improvement

The original three extraction requests each ended with HTTP 504 after about 28 seconds. The saved search and answer were preserved; a checkpoint copy was manually replayed with Gemini 3.1 Flash Lite. Three extraction calls and one narrative call returned HTTP 200 in 22.984 seconds, with no new Adzuna request. This was not an uninterrupted benchmark or automatic recovery. Twenty ads remained partially usable, and the timeout cause is unknown.

Five ad records support “Java Software Engineer”, all normalized to one advertiser. Two have identical saved 500-character snippets under different posting IDs, with differing location or company labels. This may be syndication; clipped text cannot establish distinct vacancies, independent employers or a Java requirement. I would keep “Software Engineer” until the hiring team confirms Java, then test title ranking against advertiser concentration and repeated text.

## Compiled graph

Generated locally with `build_graph(lambda _: None, InMemorySaver()).get_graph().draw_mermaid()`; this does not call Gemini or Adzuna.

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
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

## 2. High-level design

A single Python process owns the graph, the jobs adapter and local checkpoints. Both interfaces call the same start and resume functions. Only a validated model tool call can initiate job search. Only the brief builder can publish metrics.

```mermaid
flowchart TD
  A["Parse request or merge answers"] --> B{"Clear enough?"}
  B -->|No| C["Ask 1–3 questions and pause"]
  C -->|Same thread resumes| A
  B -->|Unresolved after limit| D["Explain what is missing and stop"]
  B -->|Yes| E["Prepare plan"]
  E --> F{"Review enabled?"}
  F -->|Yes| G["Pause for approval or edit"]
  F -->|No| H["Model chooses search tool arguments"]
  G -->|Valid approval| H
  H --> I["Validate and execute jobs tool"]
  I -->|No successful fetch| X["Report provider error"]
  I -->|Successful response| J["Normalize and deduplicate new rows"]
  J --> K["Send new batches for LLM analysis"]
  K --> L["Merge decisions by posting ID"]
  J -->|No new rows| L
  L -->|All analyses failed| Y["Report analysis error"]
  L -->|Valid or empty sample| M{"Enough relevant evidence?"}
  M -->|Too few and retries left| N["Broaden within approved scope"]
  N --> H
  M -->|Enough, partial failure or limit reached| O["Compute metrics and evidence sets"]
  O --> P["Validate brief and render both formats"]
```

**Why analyse before the second decision?** A search returning 50 ads can contain only three relevant jobs. Classify each new posting and extract its skill and pay evidence in a single pass. Reuse the result on later attempts. Only pool the final relevant set once for global statistics. The graph's second conditional edge sees actual qualified counts. A transport failure with no successful response exits via a separate unavailable status. A later outage keeps verified results and goes to metrics with a partial-coverage warning. The plan preparation node can simply validate and normalize the plan returned at intake.

### Decision rules

- Intake extracts role, location, country, optional seniority, work mode, currency and explicit constraints. Clear examples include “Data Analyst, Bangalore” and “Registered Nurse, Austin, Texas, US”. Omitted optional details alone never trigger a question. Preserve supplied preferences and record defaults. A recognizable city can imply a country with a visible assumption. If scope is ambiguous, ask.
- “Engineer, Texas” should ask “Which engineering discipline do you mean?” and “All of Texas or a particular city?” Accept “software, statewide” as sufficient. Ask only unresolved questions after a vague answer, at most two clarification rounds in total. Keep a blocked request resumable through an explicit correction or a fresh run. Never silently invent a discipline or city.
- Keep the first plan review **off by default**. An optional review lets a user edit title variants, location, time window and target. Validate changes before any search. Approval can be cancelled. Respect revised constraints through every retry. Never make the clear sample pause.
- Start with one title, local geography, a 30-day window and a target of 30 relevant postings. Use a bounded page size supported by the live API. Search once per round. Broaden first to an equivalent title in the same scope, then widen the window to 60 days if allowed. Without a safe synonym, widen time first or use another equivalent spelling. Do not silently relax seniority, geography, currency, remote constraints or explicit date limits.
- Cap the run at **three logical searches** including the original. If no safe new plan exists, stop early and explain. Reject a repeat query signature. For a large requested target, allow pagination within one logical plan under a separate page budget. Explicitly test a 201+ run without a default cap that makes it unreachable. The target is a stopping condition. Include all relevant rows from completed pages and note overshoot.
- Example dry trace, using synthetic counts only. Search 1 gives 40 rows, 34 unique and 18 relevant. Search 2 adds 12 unique rows including 7 relevant. Search 3 adds 6 unique rows including 2 relevant. Final sample is 27 of 52 unique, under target. No fourth search. The summary must disclose the shortfall.

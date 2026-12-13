# Historical market briefs

These samples use job ads retrieved on 12 December 2026 through
[The Adzuna API](https://www.adzuna.co.uk/). Scout generated the briefs offline
from the original saved searches and their earlier model analyses.

| Sample | Original request | Saved clarification answer | Relevant ads |
| --- | --- | --- | --- |
| [Clear](clear/brief.md) | Data Analyst, Bangalore | None | 46 of 49 unique ads |
| [Ambiguous](ambiguous/brief.md) | Engineer, Texas | Software Engineer, Austin, Texas | 17 of 50 unique ads |

Each folder contains the structured brief, canonical Markdown, and exact
clarification history. Follow a Markdown reference into `brief.json` to see
which posting IDs contributed. The private source checkpoint supplies the
individual evidence spans and provider provenance.

Both searches used a 30-day window and returned capped samples. Bangalore had
no verified pay disclosures among relevant ads. Austin had two disclosures with
unresolved currency. Neither sample supports an annual pay band. The
Low-confidence outlook is a placeholder. Job ads do not measure candidate
supply or time to hire.

## Verify and reproduce

```powershell
uv run --offline python -m scout.sample_validator --clear-profile historical --ambiguous-profile historical
```

For private reproduction, supply each source checkpoint and thread to the
validator, or render the saved analysis using `scout brief <thread-id> --db
<checkpoint>` offline. Keep checkpoints and raw provider payloads private.

To run the equivalent workflow with fresh data, set local provider credentials,
choose an unused path in `SCOUT_CHECKPOINT`, and run the original request with
`uv run scout run "<request>" --live --http-budget 1 --page-budget 1 --retries 0`.
For Texas, resume the new thread with its pending question ID and the answer
shown above. Fresh data, query results and model responses can differ. Published
figures describe the saved search date and evidence.

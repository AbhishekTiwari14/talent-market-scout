# Two hiring requests

Both selected examples use real job ads retrieved from [The Adzuna API](https://www.adzuna.co.uk/). Dates are UTC search dates. Each search covers a capped first page from a 30-day window.

| Request | Result | Files |
| --- | --- | --- |
| Data Analyst, Bangalore · 12 Dec 2026 | 46 of 49 unique ads matched. No matching ad had verified pay disclosure. | [Brief](clear/brief.md) · [JSON](clear/brief.json) · [Questions](clear/questions.json) |
| Engineer, Manchester · 13 Dec 2026 | After clarification to Software Engineer, 45 of 49 unique ads matched. | [Brief](ambiguous/brief.md) · [JSON](ambiguous/brief.json) · [Questions](ambiguous/questions.json) |

An additional historical Austin example remains in [`examples/austin`](../examples/austin/brief.md) and is still covered by the historical offline validator profile.

## Reading the Manchester result

The provider estimated 186 results; Scout fetched 50, removed one duplicate and assessed 49 unique ads. Of those, 45 were relevant, one uncertain and three irrelevant. The estimate describes the query, not the reviewed sample.

- **Pay.** Fourteen of all 49 ads had verified advertised pay; 12 of the 45 relevant ads did. Eight of those 12 had no verified pay period, including four with a one-sided range. Four strict annual GBP observations produced a median of £78,750 and a middle 50% of £73,125–£93,750. A starting band needs five strict observations, so Scout withholds one. All three salary statistics have Low confidence.
- **Incomplete fields.** Twenty ads were partially usable. Across them, 9 had an unknown salary period, 7 an unsupported salary span, 4 unsupported skills and 1 an unsupported geography span. These issue counts overlap; an ad can contribute to more than one category.
- **Skills and title.** Verified skill evidence was available in 14 of 45 matching ads. Java appeared in 7, Python in 4 and SQL in 3. The five ad records supporting “Java Software Engineer” normalize to one advertiser. Two records have identical saved 500-character snippets under different posting IDs, with different location or company labels. That could reflect syndication or reposting; the clipped records cannot establish distinct vacancies, independent employers or a Java requirement.
- **Outlook.** The brief uses a Low-confidence Competitive placeholder. A capped ad sample cannot establish candidate supply or hiring duration. Ads can overlap, be reposted or represent multiple vacancies.

To trace a figure, find `strict_median` in the Manchester JSON and follow its `support_key` into `evidence_index`. The four support IDs also underlie the quartiles. The separate `disclosure` finding identifies the 12 relevant ads with verified pay. Raw descriptions stay in the local checkpoint.

## How the examples were produced

Bangalore uses saved search and analysis results with offline rendering. Manchester paused for discipline, resumed on the same thread, then searched once. Its initial extraction made three requests; each received HTTP 504 after about 28 seconds. A separate manual recovery replayed a copy of the saved search with Gemini 3.1 Flash Lite: three extraction calls and one writer call returned HTTP 200, with no new Adzuna request. The recovery took 22.984 seconds. The original intake, clarification and tool selection used Gemini 3.1 Flash Lite. No root cause for the timeouts was established. This was not an uninterrupted benchmark or automatic checkpoint recovery.

Validate both selected sample profiles without provider calls:

```powershell
uv run --offline python -m scout.sample_validator --clear-profile historical --ambiguous-profile manchester
```

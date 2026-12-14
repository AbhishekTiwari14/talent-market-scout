"""Render the validated brief and publish both files as one directory."""

from __future__ import annotations

import html
import re
from pathlib import Path
from shutil import rmtree
from uuid import UUID, uuid4

from scout.brief import MarketBrief, clean, display_value, money, quantity
from scout.intake import IntakeError

_MARKUP = re.compile(r"([\\`*_\[\]|~])")
_BLOCK_MARKER = re.compile(r"^(?:[-+#=]|\d+[.)])(?=\s|$)")
_STOP = {
    "http_budget": "search request limit reached",
    "page_budget": "page limit reached",
    "target_reached": "posting target reached",
    "scope_exhausted": "planned search exhausted",
    "provider_error": "provider interrupted the search",
    "rate_limited": "provider rate limit reached",
    "authentication": "provider authentication failed",
}
_PAY_LIMITS = {
    "unknown_currency": "unverified currency",
    "ambiguous_currency": "ambiguous currency",
    "conflicting_currency": "conflicting currencies",
    "currency_mismatch": "a different currency",
    "unknown_period": "an unclear pay period",
    "conflicting_compensation": "conflicting pay figures",
}


def markdown_text(value: str) -> str:
    inline = " ".join(clean(value).split())
    escaped = _MARKUP.sub(r"\\\1", html.escape(inline, quote=False)).replace("@", "&#64;")
    if _BLOCK_MARKER.match(escaped):
        at = next(i for i, char in enumerate(escaped) if not char.isdigit())
        escaped = escaped[:at] + "\\" + escaped[at:]
    return escaped


def render_markdown(brief: MarketBrief, *, research_mode: str | None = None) -> str:
    facts = {item.id: item for item in brief.insights}
    refs: dict[str, str] = {}

    def ref(key: str) -> str:
        return refs.setdefault(key, f"E{len(refs) + 1}")

    def support(key: str) -> str:
        fact = facts[key]
        return f"{fact.confidence.level} (n={fact.support_n}, {ref(key)})"

    def row(key: str, label: str | None = None) -> str:
        fact = facts[key]
        name, value = markdown_text(label or fact.label), markdown_text(display_value(fact))
        return f"| {name} | {value} | {support(key)} |"

    location = markdown_text(brief.location or brief.country)
    as_of = brief.reporting_period.as_of
    when = as_of.strftime("%Y-%m-%d UTC") if as_of else "Reference date unavailable"
    scope = brief.geographic_scope.title() if brief.geographic_scope else "Scope unavailable"
    period = brief.reporting_period
    windows = ", ".join(map(str, period.executed_windows))
    window_note = (
        f" · Executed windows {windows} days"
        if period.executed_windows and period.executed_windows != (period.requested_days,)
        else ""
    )
    notes, counts, rec = brief.run_notes, brief.run_notes.counts, brief.recommendations
    pay = rec.salary
    title = markdown_text(rec.title)
    title_note = (
        f"Observed title · {support(rec.title_fact)}" if rec.title_fact else "Requested title"
    )
    if pay.band and pay.currency:
        low, high = (
            markdown_text(money(value, pay.currency)) for value in (pay.band.low, pay.band.high)
        )
        pay_text = f"{low}–{high} per year"
        pay_text += (
            f" ({', '.join(ref(key) for key in pay.band.facts)}). Confirm role level and pay basis."
        )
    else:
        pay_text = "No starting band recommended. " + markdown_text(pay.next_action)
    skills = ", ".join(f"{markdown_text(facts[key].label)} ({ref(key)})" for key in rec.skills)
    skill_text = (
        f"Prioritize {skills} where they match the role."
        if skills
        else "Confirm essential skills with the hiring team."
    )
    outlook = brief.outlook
    placeholder = outlook.reason.startswith("Insufficient evidence")
    explanation = (
        "Insufficient evidence to assess competition."
        if placeholder
        else markdown_text(outlook.reason)
    )
    outlook_keys = (
        ("relevant", "recency", "distinct_employers") if counts.relevant else ("relevant",)
    )
    outlook_refs = " · " + ", ".join(ref(key) for key in outlook_keys)
    lines = [
        f"# {markdown_text(brief.role)} — {location}",
        "",
        f"{when} · {scope} · {period.requested_days}-day search{window_note}",
        "",
        "## Executive summary",
        "",
        " ".join(map(markdown_text, brief.executive_summary)),
        "",
        "## Hiring recommendations",
        "",
        f"- **Title** · {title} ({title_note}).",
        f"- **Starting pay** · {pay_text}",
        f"- **Skills** · {skill_text}",
        "",
        "## Hiring outlook",
        "",
        f"**{outlook.label}** · {outlook.confidence.level} confidence"
        f"{' placeholder' if placeholder else ''}{outlook_refs}. {explanation}",
        "Candidate supply and time-to-hire are unmeasured.",
    ]
    if research_mode:
        lines[2:2] = [f"**Research mode · {markdown_text(research_mode)}**", ""]

    if counts.relevant:
        lines.extend(
            [
                "",
                "## Supporting market observations",
                "",
                "| Observation | Result | Confidence · support · evidence |",
                "| --- | ---: | --- |",
                row("relevant", "Matching ads"),
                row("distinct_employers", "Known employers"),
                row("recency", "Posted in the past week (dated ads)"),
                row("date_coverage", "Ads with a valid date"),
                row("employer_coverage", "Ads with a known employer"),
            ]
        )
        for key, label in (
            ("relevant_geo_local", "Local"),
            ("relevant_geo_multi_location", "Multi-location"),
            ("relevant_geo_eligible_remote", "Eligible remote"),
            ("relevant_geo_unresolved", "Location unresolved"),
        ):
            if facts[key].support_n:
                lines.append(row(key, label))
        lines.append(row("disclosure", "Ads disclosing pay"))

        def pay_view(prefix: str) -> dict[str, dict[str, object]]:
            return {
                key.removeprefix(prefix): fact.model_dump(
                    exclude={"id", "metric", "label", "caveats"}
                )
                for key, fact in facts.items()
                if key.startswith(prefix)
            }

        same_pay = pay_view("strict_") == pay_view("contextual_")
        for basis in ("strict",) if same_pay else ("strict", "contextual"):
            label = "Comparable pay" if same_pay else f"{basis.title()} comparable pay"
            lines.append(row(f"{basis}_coverage", label))
            for stat, name in (
                ("observation", "Annual observation"),
                ("p25", "Annual P25"),
                ("median", "Annual median"),
                ("p75", "Annual P75"),
            ):
                key = f"{basis}_{stat}"
                if key in facts:
                    lines.append(row(key, name if same_pay else f"{basis.title()} {name}"))
        for fact in brief.insights:
            if fact.metric == "skill":
                lines.append(row(fact.id))
        employers = [
            f"{markdown_text(fact.label)} ({support(fact.id)})"
            for fact in brief.insights
            if fact.metric == "employer"
        ]
        if employers:
            lines.extend(["", "Employers appearing most often · " + ", ".join(employers) + "."])
        lines.extend(
            [
                "",
                "Support (n) counts ads used to assess each measure.",
            ]
        )
        lines.append(
            "Disclosure counts any verified advertised pay. Comparable pay uses a common "
            "currency and annual basis."
        )
        if not same_pay:
            lines.append("Contextual pay can include currency inferred from the posting's market.")
        if reasons := sorted(
            {_PAY_LIMITS[key] for key in notes.salary_exclusions if key in _PAY_LIMITS}
        ):
            lines.append("Pay exclusions include " + ", ".join(reasons) + ".")
        if any(fact.metric == "skill" for fact in brief.insights):
            lines.append("An unmentioned skill has unknown status in a partial snippet.")

    lines.extend(["", "## Run notes and limitations", ""])
    stop = _STOP.get(notes.termination or "")
    coverage = f"- Search coverage was {notes.coverage}"
    lines.append(coverage + (f" ({stop})." if stop else "."))
    if notes.original_request:
        lines.append(f"- Original request · {markdown_text(notes.original_request)}")
    if counts.unique:
        reviewed = quantity(counts.analysed, "ad")
        unique = quantity(counts.unique, "unique ad")
        other = ", ".join(
            f"{count:,} {label}"
            for count, label in (
                (counts.uncertain, "uncertain"),
                (counts.irrelevant, "out of scope"),
                (counts.failed, "analysis failed"),
            )
            if count
        )
        lines.append(
            f"- Analysed {reviewed} from {unique} against a target of {counts.target:,}."
            + (f" Other outcomes · {other}." if other else "")
        )
    else:
        lines.append(f"- Analysed 0 ads against a target of {counts.target:,}.")
    if notes.clarifications:
        for item in notes.clarifications:
            questions = " / ".join(map(markdown_text, item.questions))
            lines.append(f"- Clarification · {questions} Answer · {markdown_text(item.answer)}")
    elif notes.clarification_status == "none_needed":
        lines.append("- No clarification was needed.")
    else:
        lines.append("- Historical clarification details are unavailable.")
    for assumption in notes.assumptions:
        lines.append(f"- Planning assumption · {markdown_text(assumption)}")
    if notes.queries:
        query = notes.queries[0]
        estimates = [page.provider_total for page in query.pages if page.provider_total is not None]
        if estimates and brief.source.url:
            estimate = quantity(estimates[0], "match", "matches")
            lines.append(f"- Provider estimate for the first query · {estimate}.")
        if len(notes.queries) > 1:
            lines.append(
                f"- Executed {len(notes.queries)} queries. Query changes are listed in the JSON."
            )
    if counts.relevant:
        lines.append(
            "- Confidence applies to the observed ads. An ad can cover multiple vacancies."
        )
        lines.extend(
            f"- {markdown_text(item)}"
            for item in brief.limitations
            if not item.startswith(
                ("Observed advertisements", "Search completeness", "Verified sample fell short")
            )
        )
    lines.extend(["", "## Evidence and attribution", ""])
    if refs:
        lines.extend(
            [
                "See `brief.json` for supporting ads, denominators and confidence details.",
                "",
                ", ".join(f"{value}=`{key}`" for key, value in refs.items()),
                "",
            ]
        )
    lines.extend(
        [
            f"Source · [{brief.source.name}]({brief.source.url})"
            if brief.source.url
            else f"Source · {brief.source.name}",
            "",
        ]
    )
    return "\n".join(lines)


def brief_documents(brief: MarketBrief, *, research_mode: str | None = None) -> tuple[str, str]:
    """Return the same validated JSON and Markdown for disk and UI downloads."""
    data = brief.model_dump_json(indent=2) + "\n"
    verified = MarketBrief.model_validate_json(data)
    return data, render_markdown(verified, research_mode=research_mode)


def export_brief(brief: MarketBrief, root: Path, thread_id: str) -> Path:
    target = root / str(UUID(thread_id))
    data, markdown = brief_documents(brief)
    root.mkdir(parents=True, exist_ok=True)
    if target.is_symlink() or (target.exists() and not target.is_dir()):
        raise IntakeError("Invalid export directory")
    if target.exists():
        if (
            (target / "brief.json").is_file()
            and (target / "brief.md").is_file()
            and not any((target / name).is_symlink() for name in ("brief.json", "brief.md"))
            and (target / "brief.json").read_text(encoding="utf-8") == data
            and (target / "brief.md").read_text(encoding="utf-8") == markdown
        ):
            return target
        raise IntakeError("Export directory already contains a different or incomplete brief")
    # Create the staging directory directly under root so its ACL is inherited
    # from the export parent on Windows, then publish both files atomically.
    staging = root / f".brief-{uuid4()}"
    staging.mkdir()
    try:
        (staging / "brief.json").write_text(data, encoding="utf-8", newline="\n")
        (staging / "brief.md").write_text(markdown, encoding="utf-8", newline="\n")
        staging.rename(target)
    finally:
        if staging.exists():
            rmtree(staging)
    return target

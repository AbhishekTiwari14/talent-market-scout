"""Render the validated brief and publish both files as one directory."""

from __future__ import annotations

import html
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

from scout.brief import Insight, MarketBrief, display_value, money
from scout.intake import IntakeError

_PUNCTUATION = re.compile(r"([\\`*_{}\[\]()<>#+.!|~:$@=\-])")


def markdown_text(value: str) -> str:
    inline = " ".join(value.split())
    return _PUNCTUATION.sub(r"\\\1", html.escape(inline, quote=False).replace("&gt;", "&#62;"))


def render_markdown(brief: MarketBrief) -> str:
    facts = {item.id: item for item in brief.insights}
    location = brief.location or brief.country
    as_of = brief.reporting_period.as_of
    when = as_of.strftime("%Y-%m-%d UTC") if as_of else "reference date unavailable"
    scope = brief.geographic_scope or "scope unavailable"
    lines = [
        f"# {markdown_text(brief.role)} — {markdown_text(location)}",
        "",
        f"{scope.title()} scope · {brief.reporting_period.requested_days}-day request · {when}",
        "",
        "## Executive summary",
        "",
        " ".join(map(markdown_text, brief.executive_summary)),
        "",
        "## Market insights",
    ]
    refs: dict[str, str] = {}

    def measure(fact: Insight) -> str:
        if fact.id not in refs:
            refs[fact.id] = f"E{len(refs) + 1}"
        confidence = markdown_text(fact.confidence.explanation)
        label = markdown_text(fact.label)
        qualifiers = " ".join(map(markdown_text, fact.caveats)) if fact.metric != "skill" else ""
        return (
            f"- **{label}** · {markdown_text(display_value(fact))} · "
            f"{fact.confidence.level} confidence ({refs[fact.id]}). {confidence}"
            + (f" {qualifiers}" if qualifiers else "")
        )

    for section, heading in (
        ("demand", "Demand"),
        ("compensation", "Compensation"),
        ("skills", "Skills"),
    ):
        lines.extend(["", f"### {heading}", ""])
        if section == "compensation":
            currency = brief.recommendations.salary.currency or "unverified"
            lines.extend([f"Reporting basis is {currency} per year.", ""])
        for fact in brief.insights:
            if fact.section != section or fact.id == "suggested_title":
                continue
            if section == "demand" and fact.id.startswith("relevant_geo_") and not fact.value:
                continue
            if section == "compensation" and fact.id in {
                "advertised_pay",
                "strict_comparable",
                "contextual_comparable",
            }:
                continue  # The corresponding rate includes the numerator and denominator.
            if section == "compensation" and fact.id.startswith(("strict_", "contextual_")):
                if fact.id.endswith(("_p25", "_median", "_p75", "_observation")):
                    label = "Strict" if fact.id.startswith("strict_") else "Contextual"
                    fact = fact.model_copy(update={"label": f"{label} {fact.label}"})
            lines.append(measure(fact))
        if section == "skills":
            lines.extend(["", "An unmentioned skill has unknown status in a partial snippet."])
    rec = brief.recommendations
    title_note = markdown_text(rec.title_reason)
    if rec.title_fact:
        title_fact = facts[rec.title_fact]
        refs[rec.title_fact] = f"E{len(refs) + 1}"
        title_note += f" {title_fact.support_n} supporting ads ({refs[rec.title_fact]})."
    pay = rec.salary
    if pay.band and pay.currency:
        pay_text = (
            f"{money(pay.band.low, pay.currency)}–{money(pay.band.high, pay.currency)} per year"
        )
        pay_text += " (" + ", ".join(refs[key] for key in pay.band.facts) + ")"
    else:
        pay_text = "No starting band recommended"
    names = ", ".join(markdown_text(facts[key].label) for key in rec.skills)
    lines.extend(
        [
            "",
            "## Hiring recommendations",
            "",
            f"- **Title** · {markdown_text(rec.title)}. {title_note}",
            f"- **Starting pay** · {pay_text}. "
            f"{markdown_text(pay.reason)} {markdown_text(pay.next_action)}",
            f"- **Skills** · {names + '. ' if names else ''}{markdown_text(rec.skills_guidance)}",
            "",
            "## Hiring outlook",
            "",
            f"**{brief.outlook.label}** · {brief.outlook.confidence.level} confidence. "
            f"{markdown_text(brief.outlook.reason)}",
            "",
            "Demand-pressure proxy from ads. Candidate supply and time-to-hire are unmeasured.",
            "",
            "## Run notes and limitations",
            "",
        ]
    )
    notes, counts = brief.run_notes, brief.run_notes.counts
    if notes.original_request is not None:
        lines.append(f"- Request · {markdown_text(notes.original_request)}")
    else:
        lines.append("- Original request unavailable.")
    if notes.clarification_status == "answered":
        for item in notes.clarifications:
            questions = " / ".join(map(markdown_text, item.questions))
            lines.append(f"- Clarification · {questions} → {markdown_text(item.answer)}")
    else:
        lines.append(
            "- No clarification was needed."
            if notes.clarification_status == "none_needed"
            else "- Clarification history unavailable."
        )
    fetched = counts.fetched if counts.fetched is not None else "unavailable"
    rejected = counts.rejected if counts.rejected is not None else "unavailable"
    duplicate = counts.duplicate if counts.duplicate is not None else "unavailable"
    lines.extend(
        [
            f"- Target {counts.target} · fetched {fetched} · unique {counts.unique} · analysed "
            f"{counts.analysed} · relevant {counts.relevant} · uncertain {counts.uncertain} · "
            f"irrelevant {counts.irrelevant} · failed {counts.failed}.",
            f"- Search coverage {notes.coverage} · stop reason "
            f"{markdown_text((notes.termination or 'unavailable').replace('_', ' '))}.",
        ]
    )
    lines.append(f"- Rejected {rejected} · duplicates {duplicate}.")
    if notes.recency_cutoff:
        lines.append(f"- Seven-day recency cutoff · {notes.recency_cutoff:%Y-%m-%d %H:%M UTC}.")
    if notes.assumptions:
        lines.append(f"- Plan assumptions · {' / '.join(map(markdown_text, notes.assumptions))}")
    if notes.queries:
        lines.append("- Provider totals below are per-query estimates. Searches can overlap.")
        for query in notes.queries:
            pages = ", ".join(
                f"page {page.page} fetched {page.fetched}, provider estimate "
                f"{page.provider_total if page.provider_total is not None else 'unavailable'}"
                for page in query.pages
            )
            lines.append(
                f"  - {markdown_text(query.title)} · {query.window_days or 'unavailable'} days · "
                f"{markdown_text(query.change)} · {pages or 'no page fetched'}."
            )
    lines.extend(f"- {markdown_text(item)}" for item in brief.limitations)
    if notes.salary_exclusions:
        lines.append("- Salary exclusions are indexed by reason in the JSON audit.")
    if notes.fallback_reason:
        lines.append(f"- Grounded fallback · {notes.fallback_reason.replace('_', ' ')}.")
    lines.extend(["", "## Evidence and attribution", ""])
    lines.append("References resolve to supporting and eligible posting sets in `brief.json`.")
    lines.append("")
    lines.append(" · ".join(f"{ref} `{key}`" for key, ref in refs.items()))
    lines.extend(
        [
            "",
            f"Source · [{brief.source.name}]({brief.source.url})"
            if brief.source.url
            else "Source · Synthetic fixture",
            "",
        ]
    )
    return "\n".join(lines)


def export_brief(brief: MarketBrief, root: Path, thread_id: str) -> Path:
    target = root / str(UUID(thread_id))
    data = brief.model_dump_json(indent=2) + "\n"
    verified = MarketBrief.model_validate_json(data)
    markdown = render_markdown(verified)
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
    # The sibling directory is only made visible under the run ID after both writes succeed.
    with TemporaryDirectory(prefix=".brief-", dir=root) as scratch:
        staging = Path(scratch) / "pair"
        staging.mkdir()
        (staging / "brief.json").write_text(data, encoding="utf-8", newline="\n")
        (staging / "brief.md").write_text(markdown, encoding="utf-8", newline="\n")
        staging.rename(target)
    return target

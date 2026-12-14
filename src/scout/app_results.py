"""Recruiter dashboard and bounded drill-down for a validated market brief."""

import re
from collections.abc import Iterable

import streamlit as st

from scout.app_session import AnalysisSession, Phase
from scout.brief import Insight, MarketBrief, clean, display_value, money, percentage
from scout.brief_export import brief_documents, markdown_text

METRICS = (
    ("relevant", "Relevant ads"),
    ("distinct_employers", "Employers"),
    ("recency", "New in 7 days"),
    ("disclosure", "Pay disclosed"),
)
STAGES = {
    "intake": "Understood request",
    "prepare_plan": "Prepared search plan",
    "fetch_page": "Attempted posting retrieval",
    "validate_analysis": "Reviewed posting evidence",
    "compute_metrics": "Calculated market insights",
    "validate_brief": "Validated market brief",
}


def show_run_details(session: AnalysisSession) -> None:
    details = session.details
    if not details:
        return
    with st.expander("Run details"):
        occurred = [label for node, label in STAGES.items() if node in details.trace]
        if session.phase in (Phase.WAITING, Phase.UNRESOLVED, Phase.FAILED) and occurred:
            occurred[0] = "Reviewed intake"
        if occurred:
            st.text(" → ".join(occurred))
        st.text(
            f"{details.rounds} search rounds · {details.attempts} HTTP attempts · "
            f"{details.selection_calls} tool selections · {details.extraction_calls} extraction "
            f"calls · {details.writer_calls} writer invocations"
        )
        if details.stop:
            st.text(f"Stop reason · {details.stop.replace('_', ' ')}")
        if session.brief:
            notes = session.brief.run_notes
            counts = notes.counts
            st.text(
                f"{counts.fetched if counts.fetched is not None else 'Unknown'} fetched · "
                f"{counts.unique} unique · {counts.analysed} analysed · "
                f"{counts.relevant} relevant · "
                f"{counts.uncertain} uncertain · {counts.failed} analysis failures"
            )
            for query in notes.queries:
                scope = query.location or query.country
                st.text(
                    f"Round {query.number} · {query.title} · {scope} · "
                    f"{query.window_days or 'Unspecified'}-day window · "
                    f"{query.change.replace('_', ' ')}"
                )
            for assumption in notes.assumptions:
                st.caption(markdown_text(assumption))


def _ranked(facts: Iterable[Insight], *, noun: str) -> None:
    data = [
        {"name": item.label, "count": item.support_n, "eligible": item.denominator_n}
        for item in facts
        if item.support_n > 0
    ][:10]
    if not data:
        st.caption(f"No verified {noun} observations in this sample.")
        return
    count: dict[str, object] = {"field": "count", "type": "quantitative", "title": "Verified ads"}
    counts = " · ".join(f"{row['name']} {row['count']}/{row['eligible']}" for row in data)
    st.vega_lite_chart(
        {
            "height": {"step": 28},
            "data": {"values": data},
            "encoding": {
                "y": {"field": "name", "sort": "-x", "title": None, "axis": {"labelLimit": 125}},
                "x": {**count, "axis": {"tickCount": 6, "tickMinStep": 1}},
                "tooltip": [
                    {"field": "name", "title": "Finding"},
                    count,
                    {"field": "eligible", "title": "Eligible ads"},
                ],
            },
            "layer": [
                {"mark": {"type": "bar", "cornerRadiusEnd": 4, "color": "#7555DE"}},
                {
                    "mark": {"type": "text", "align": "right", "dx": -5, "color": "white"},
                    "encoding": {"text": {"field": "count"}},
                },
            ],
        },
        width="stretch",
        alt=f"Observed {noun} coverage by verified ad count. {clean(counts)}",
    )
    st.caption(markdown_text(counts))


def _pay_views(facts: dict[str, Insight]) -> None:
    fields = ("coverage", "comparable", "observation", "p25", "median", "p75")
    ignored = {"id", "metric", "label", "caveats"}

    def view(prefix: str) -> dict[str, object]:
        return {
            field: facts[f"{prefix}_{field}"].model_dump(exclude=ignored)
            for field in fields
            if f"{prefix}_{field}" in facts
        }

    same = view("strict") == view("contextual")
    for prefix in ("strict",) if same else ("strict", "contextual"):
        heading = "Comparable pay" if same else f"{prefix.title()} comparable pay"
        coverage = facts[f"{prefix}_coverage"]
        st.markdown(f"**{heading}** · {display_value(coverage)} · {coverage.confidence.level}")
        if median := facts.get(f"{prefix}_median"):
            lower, upper = facts[f"{prefix}_p25"], facts[f"{prefix}_p75"]
            currency = median.unit.removesuffix("/year")
            st.text(
                f"Annual median {display_value(median)} · Middle 50% "
                f"{display_value(lower)} to {display_value(upper)}"
            )
            st.caption(f"{currency} per year · {median.support_n} observations")
        elif observation := facts.get(f"{prefix}_observation"):
            st.text(f"One annual observation · {display_value(observation)}")
        else:
            st.caption("No observations on a comparable annual basis.")
    if not same:
        st.caption("Contextual pay can include currency inferred from the posting's market.")


def _show_evidence(session: AnalysisSession, brief: MarketBrief, facts: dict[str, Insight]) -> None:
    st.subheader("Evidence explorer", anchor=False)
    selected = st.selectbox(
        "Finding", options=list(facts), format_func=lambda key: facts[key].label
    )
    fact = facts[selected]
    index = brief.evidence_index
    support, eligible = index[fact.support_key], index[fact.eligible_key]
    numerator = index[fact.numerator_key] if fact.numerator_key else None
    with st.expander("Evidence and limitations", expanded=True):
        st.text(f"{fact.label} · {display_value(fact)}")
        st.text(
            f"{fact.confidence.level} confidence · {fact.support_n:,} supporting · "
            f"{fact.denominator_n:,} eligible"
        )
        st.caption(markdown_text(fact.confidence.explanation))
        for caveat in fact.caveats:
            st.caption(markdown_text(caveat))
        evidence = numerator if numerator is not None else support
        if evidence:
            examples = session.evidence_quotes(fact)
            if examples:
                st.markdown("**Example postings**")
                for posting, quote in examples.items():
                    st.text(f"{clean(posting)} · {clean(quote)}")
            else:
                st.caption("Exported membership is available. No source excerpt was resolved.")
        if fact.section == "compensation":
            for reason, ids in sorted(brief.run_notes.salary_exclusions.items()):
                st.caption(f"{reason.replace('_', ' ').capitalize()} · {len(ids)} ads")
        with st.expander("Posting IDs"):
            if numerator == support:
                _show_ids("Numerator and supporting membership", support)
            else:
                if numerator is not None:
                    _show_ids("Numerator membership", numerator)
                _show_ids("Supporting membership", support)
            _show_ids("Eligible membership", eligible)


def _show_ids(label: str, ids: tuple[str, ...]) -> None:
    st.markdown(f"**{label}** · {len(ids):,} ads")
    if ids:
        st.text(", ".join(clean(item)[:100] for item in ids[:8]))
    if len(ids) > 8:
        st.caption("Showing the first 8 IDs. The JSON download contains the full membership.")


def show_brief(session: AnalysisSession, brief: MarketBrief) -> None:
    period = brief.reporting_period
    location = brief.location or brief.country
    scope = brief.geographic_scope or "unspecified scope"
    date = period.as_of.strftime("%Y-%m-%d UTC") if period.as_of else "Reference date unavailable"
    windows = period.executed_windows or (period.requested_days,)
    window = " / ".join(str(days) for days in windows) + " days"
    research_mode = (
        "Synthetic demonstration"
        if brief.source.name == "Synthetic fixture"
        else "Live provider results"
    )
    json_data, markdown = brief_documents(brief, research_mode=research_mode)
    stem = re.sub(r"[^a-z0-9]+", "-", f"{brief.role}-{location}".lower()).strip("-")[:70]
    prefix = "synthetic-" if brief.source.name == "Synthetic fixture" else ""
    stem = f"{prefix}market-brief-{stem}"
    with st.container(key="report-head", horizontal=True, vertical_alignment="center"):
        with st.container(key="heading", gap=None):
            st.header(markdown_text(brief.recommendations.title), anchor=False)
            st.text(f"{location} · {scope.title()} · {window} · {date}")
            st.caption(f"{brief.run_notes.coverage.title()} search coverage")
        with st.popover("Download", icon=":material/download:", key="download"):
            st.download_button(
                "Download Markdown",
                markdown,
                f"{stem}.md",
                "text/markdown",
                icon=":material/description:",
                on_click="ignore",
                width="stretch",
            )
            st.download_button(
                "Download JSON",
                json_data,
                f"{stem}.json",
                "application/json",
                icon=":material/data_object:",
                on_click="ignore",
                width="stretch",
            )
    if brief.source.url:
        st.link_button(brief.source.name, brief.source.url)

    facts = {item.id: item for item in brief.insights}
    with st.container(key="stats"):
        columns = st.columns(4)
        for column, (key, label) in zip(columns, METRICS, strict=True):
            fact = facts[key]
            value = (
                percentage(fact.value)
                if fact.value is not None and fact.unit == "share"
                else display_value(fact)
            )
            with column:
                st.metric(label, value)
                detail = (
                    f"{fact.numerator_n} of {fact.denominator_n} ads"
                    if fact.numerator_n is not None
                    else f"{fact.support_n} supporting ads"
                )
                st.caption(f"{detail}  \n{fact.confidence.level} confidence")
    if (
        brief.run_notes.coverage != "complete"
        or brief.run_notes.counts.relevant < brief.run_notes.counts.target
    ):
        st.warning(
            f"Search coverage is {brief.run_notes.coverage}. "
            f"The sample contains {brief.run_notes.counts.relevant} verified relevant ads "
            f"against a target of {brief.run_notes.counts.target}. Counts describe observed ads."
        )
    failed = brief.run_notes.counts.failed
    if failed:
        st.warning(
            f"Gemini could not assess {failed} of {brief.run_notes.counts.unique} unique postings. "
            "They are excluded from market counts. Search coverage describes retrieved postings."
        )

    with st.container(key="summary"):
        st.subheader("Market snapshot", anchor=False)
        st.markdown(markdown_text(" ".join(brief.executive_summary)))
    rec = brief.recommendations
    with st.container(key="guidance"):
        st.subheader("Hiring recommendations", anchor=False)
        with st.container(key="decisions"):
            with st.container(key="job-title"):
                st.markdown(":material/work_outline:  Suggested job title")
                st.text(rec.title)
                st.caption(markdown_text(rec.title_reason))
            with st.container(key="pay"):
                st.markdown(":material/payments:  Starting pay")
                pay = rec.salary
                if pay.band and pay.currency:
                    st.text(
                        f"{money(pay.band.low, pay.currency)} to "
                        f"{money(pay.band.high, pay.currency)} per year"
                    )
                else:
                    st.text("No starting salary band recommended")
                st.caption(markdown_text(f"{pay.reason} {pay.next_action}"))
            with st.container(key="skills"):
                st.markdown(":material/layers:  Skills to emphasize")
                if rec.skills:
                    st.text(", ".join(facts[key].label for key in rec.skills))
                st.caption(markdown_text(rec.skills_guidance))
            with st.container(key="outlook"):
                st.markdown(":material/trending_up:  Hiring outlook")
                outlook = brief.outlook
                placeholder = (
                    " · Limited evidence"
                    if outlook.reason.startswith("Insufficient evidence")
                    else ""
                )
                st.text(f"{outlook.label} · {outlook.confidence.level} confidence{placeholder}")
                st.caption(markdown_text(outlook.reason))
                st.caption("Based on ads. Candidate supply and time to hire are unmeasured.")

    with st.container(key="insights"):
        skills, employers, geography, compensation = st.tabs(
            ["Skills", "Employers", "Geography", "Compensation"]
        )
        with skills:
            _ranked((fact for fact in brief.insights if fact.metric == "skill"), noun="skill")
            st.caption("An unmentioned skill has unknown status in a partial job snippet.")
        with employers:
            _ranked((fact for fact in brief.insights if fact.metric == "employer"), noun="employer")
            st.caption(f"Known employer coverage · {display_value(facts['employer_coverage'])}")
        with geography:
            _ranked(
                (fact for fact in brief.insights if fact.id.startswith("relevant_geo_")),
                noun="geographic",
            )
        with compensation:
            st.text(f"Explicit salary disclosure · {display_value(facts['disclosure'])}")
            _pay_views(facts)
    with st.container(key="proof"):
        _show_evidence(session, brief, facts)
    with st.expander("Sample limitations"):
        for limitation in brief.limitations:
            st.markdown("- " + markdown_text(limitation))

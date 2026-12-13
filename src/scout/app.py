"""Local recruiter interface. Run with uv run streamlit run src/scout/app.py."""

import streamlit as st

from scout.app_results import show_brief, show_run_details
from scout.app_session import DEFAULT_POLICY, DEMO, LIVE, AnalysisSession, Mode, Phase, live_ready
from scout.brief import clean
from scout.demo import EXAMPLES
from scout.graph import LiveWorkflow


def _advanced(disabled: bool, key: str) -> LiveWorkflow:
    with st.expander("Advanced search settings"):
        st.caption(
            "Live defaults target 30 relevant ads with an initial 30-day window. "
            "Include a different target, date limit, or other constraint in the request."
        )
        first, second, third = st.columns(3)
        http_budget = first.number_input(
            "Adzuna HTTP attempt limit", 1, 3, 3, disabled=disabled, key=f"http-{key}"
        )
        pages = second.number_input(
            "Pages per logical search", 1, 3, 1, disabled=disabled, key=f"pages-{key}"
        )
        retries = third.number_input(
            "Retries per page", 0, 2, 0, disabled=disabled, key=f"retries-{key}"
        )
        analysis = first.number_input(
            "Extraction call limit", 1, 24, 24, disabled=disabled, key=f"analysis-{key}"
        )
        writer = second.number_input(
            "Writer call limit", 0, 2, 2, disabled=disabled, key=f"writer-{key}"
        )
        st.caption(
            "Up to three logical searches. Every HTTP retry uses one attempt. Extraction "
            "runs sequentially. Gemini intake and search tool selection have their own "
            "graph limits in addition to the extraction and writer limits above."
        )
    return {
        **DEFAULT_POLICY,
        "http_budget": http_budget,
        "pages_per_round": pages,
        "retries": retries,
        "analysis_budget": analysis,
        "writer_budget": writer,
    }


def _set_example(key: str, example: str) -> None:
    st.session_state[key] = example


def _landing(session: AnalysisSession) -> None:
    st.markdown("Turn a hiring request into an evidence-backed brief on demand, skills and pay.")
    mode: Mode = st.radio(
        "Data mode",
        (DEMO, LIVE),
        index=1 if session.mode == LIVE else 0,
        horizontal=True,
        key=f"mode-{session.form_id}",
    )
    configured = live_ready()
    if mode == DEMO:
        st.info("Synthetic demonstration · Sample postings are fictional. No providers are called.")
    else:
        st.info("Live research · Starting or continuing an analysis can use provider quota.")
    st.caption(
        "Live providers configured locally."
        if configured
        else "Live access needs ADZUNA_APP_ID, ADZUNA_APP_KEY and GOOGLE_API_KEY "
        "in your local .env."
    )
    request_key = f"request-{session.form_id}"
    st.markdown("**Example hiring requests**")
    with st.container(horizontal=True):
        for i, example in enumerate(EXAMPLES):
            st.button(
                example,
                key=f"example-{i}-{session.form_id}",
                on_click=_set_example,
                args=(request_key, example),
            )
    if mode == DEMO:
        st.caption(
            "Data Analyst includes pay, Engineer requires clarification, and Senior Backend "
            "Engineer demonstrates sparse coverage."
        )
    with st.form(f"start-{session.form_id}", border=False, enter_to_submit=False):
        request = st.text_area(
            "Hiring request",
            placeholder="Enter a role, location and any hiring constraints",
            max_chars=4000,
            key=request_key,
        )
        label = "Generate live market brief" if mode == LIVE else "Generate market brief"
        submitted = st.form_submit_button(label, type="primary")
    policy = _advanced(mode == DEMO, session.form_id)
    if submitted:
        with st.spinner("Processing your hiring request…", show_time=True):
            session.begin(request, mode, policy)
        if session.phase != Phase.IDLE:
            st.rerun()
    if session.message:
        st.warning(session.message)


def _clarify(session: AnalysisSession) -> None:
    assert session.pending is not None
    st.header("Clarify the hiring scope")
    st.caption("Original request")
    st.text(clean(session.request))
    for question in session.pending["questions"]:
        st.text(clean(question))
    if session.mode == DEMO:
        st.caption("Try “software engineering, statewide” or “software engineering, Austin”.")
    question_id = session.pending["question_id"]
    key = f"{session.form_id}-{session.clarification_round}"
    with st.form(f"clarify-{key}", border=False, enter_to_submit=False):
        answer = st.text_area("Answer the questions together", max_chars=2000, key=f"answer-{key}")
        submitted = st.form_submit_button("Continue analysis", type="primary")
    if submitted:
        with st.spinner("Continuing the analysis…", show_time=True):
            session.answer(question_id, answer)
        if session.phase != Phase.WAITING or (
            session.pending is not None and session.pending["question_id"] != question_id
        ):
            st.rerun()
    if session.message:
        st.warning(session.message)


def main() -> None:
    st.set_page_config(page_title="Talent Market Scout", layout="wide")
    if "analysis" not in st.session_state:
        st.session_state["analysis"] = AnalysisSession()
    session: AnalysisSession = st.session_state["analysis"]
    with st.container(
        horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"
    ):
        st.title("Talent Market Scout")
        if session.phase not in (Phase.IDLE, Phase.PROCESSING) and st.button("New analysis"):
            st.session_state["analysis"] = session.fresh()
            st.rerun()
    if session.phase == Phase.IDLE:
        _landing(session)
        return
    if session.mode == DEMO:
        st.info("Synthetic demonstration · Fictional postings and employers")
    else:
        st.caption("Live market research")
    if session.phase == Phase.WAITING:
        _clarify(session)
    elif session.brief:
        show_brief(session, session.brief)
    elif session.phase == Phase.PROCESSING:
        st.info("Analysis is in progress.")
    else:
        st.header(
            "More information needed" if session.phase == Phase.UNRESOLVED else "Brief unavailable"
        )
        st.text(clean(session.request))
        st.text(clean(session.message))
        if session.phase == Phase.UNRESOLVED and session.mode == DEMO:
            st.caption("For this demo, restart with “Engineer, Texas” and clarify the scope.")
    show_run_details(session)


if __name__ == "__main__":
    main()

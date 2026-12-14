"""Conversation and report workspace. Launch with streamlit run src/scout/app.py."""

import html
from base64 import b64encode
from pathlib import Path
from time import perf_counter
from typing import Any

import streamlit as st

from scout.app_progress import ResearchProgressState, format_elapsed
from scout.app_results import show_brief, show_run_details
from scout.app_session import DEFAULT_POLICY, DEMO, LIVE, AnalysisSession, Mode, Phase, live_ready
from scout.brief import clean
from scout.brief_export import markdown_text
from scout.demo import EXAMPLES
from scout.graph import LiveWorkflow
from scout.public_live import PublicLiveConfig, PublicLiveLedger, public_live_config
from scout.runner import ProgressEvent

UI = Path(__file__).with_name("ui")
PROMPTS = (
    ("Data Analyst", "Bangalore", "bar_chart"),
    ("Engineer", "Texas", "code"),
    ("Senior Backend Engineer", "Bengaluru · Hybrid", "layers"),
)


def _advanced(key: str, active: bool) -> LiveWorkflow:
    with st.popover("Settings", icon=":material/tune:", key="settings"):
        st.subheader("Search settings", anchor=False)
        st.caption(
            "Live searches aim for 30 matches in 30 days. You can specify a different "
            "target or date range in your request."
        )
        st.caption(
            "Live providers configured locally."
            if live_ready()
            else "Live needs ADZUNA_APP_ID, ADZUNA_APP_KEY and GOOGLE_API_KEY in your local .env."
        )
        if not active:
            st.caption("Switch to Live to change these limits.")
        policy = DEFAULT_POLICY.copy()
        policy["http_budget"] = st.number_input(
            "Adzuna HTTP attempt limit", 1, 3, 3, disabled=not active, key=f"http-{key}"
        )
        policy["pages_per_round"] = st.number_input(
            "Pages per logical search", 1, 3, 1, disabled=not active, key=f"pages-{key}"
        )
        policy["retries"] = st.number_input(
            "Retries per page", 0, 2, 0, disabled=not active, key=f"retries-{key}"
        )
        policy["analysis_budget"] = st.number_input(
            "Extraction call limit", 1, 24, 24, disabled=not active, key=f"analysis-{key}"
        )
        policy["writer_budget"] = st.number_input(
            "Writer call limit", 0, 2, 2, disabled=not active, key=f"writer-{key}"
        )
        st.caption(
            "Up to three searches. Retries count toward the HTTP limit. Gemini intake "
            "and tool selection have separate limits."
        )
    return policy


def _render_research_status(slot: Any, state: ResearchProgressState) -> None:
    label = html.escape(state.label, quote=True)
    detail = html.escape(state.detail, quote=True)
    elapsed = html.escape(f"Elapsed {format_elapsed(state.elapsed_seconds)}", quote=True)
    indicator_class = (
        "scout-indicator scout-indicator-paused" if state.failed else "scout-indicator"
    )
    with slot.container():
        st.html(
            f"""
            <div class="scout-research-status" role="status" aria-live="polite" aria-atomic="true">
              <div class="scout-status-row">
                <span class="{indicator_class}" aria-hidden="true"></span>
                <span class="scout-status-text">{label}</span>
              </div>
              <div class="scout-status-meta">
                <span>{detail}</span>
                <span class="scout-elapsed">{elapsed}</span>
              </div>
              <div class="scout-progress-track" aria-hidden="true">
                <div class="scout-progress-bar"></div>
              </div>
            </div>
            """
        )
        if state.activity:
            with st.expander("Research activity", expanded=False):
                for entry in state.activity:
                    st.caption(markdown_text(entry))


def _render_research_card(state: ResearchProgressState) -> Any:
    with st.container(key="researching"):
        st.subheader("Researching your hiring request", anchor=False)
        slot = st.empty()
        _render_research_status(slot, state)
        return slot


def _header(session: AnalysisSession) -> tuple[LiveWorkflow, Any]:
    recent: list[AnalysisSession] = st.session_state.setdefault("recent", [])
    if session.brief and all(item.thread_id != session.thread_id for item in recent):
        recent.insert(0, session)
        del recent[5:]
    policy = DEFAULT_POLICY.copy()
    with st.container(key="topbar", horizontal=True, vertical_alignment="center", gap="small"):
        st.title("Talent Market Scout", anchor=False)
        with st.container(key="topbar-nav", width="content"):
            nav_slot = st.empty()
            if session.phase != Phase.PROCESSING:
                with nav_slot.container(horizontal=True, vertical_alignment="center", gap="small"):
                    if session.phase == Phase.IDLE or session.brief:
                        with st.popover(
                            "History", icon=":material/history:", key=f"history-{session.form_id}"
                        ):
                            st.subheader("Recent briefs", anchor=False)
                            st.caption(
                                "Up to five finished briefs from this tab. "
                                "Refreshing clears this list."
                            )
                            if not recent:
                                st.write("Your first brief will appear here.")
                            for item in recent:
                                assert item.brief is not None
                                market = item.brief
                                label = f"{market.role} · {market.location or market.country}"
                                if st.button(
                                    markdown_text(label),
                                    key=f"open-{item.form_id}",
                                    width="stretch",
                                ):
                                    st.session_state.analysis = item
                                    st.rerun()
                                st.caption(
                                    f"{item.mode} · {market.run_notes.counts.relevant} matching ads"
                                )
                    if session.phase == Phase.IDLE and not session.public:
                        policy = _advanced(
                            session.form_id,
                            st.session_state.get(f"mode-{session.form_id}", session.mode) == LIVE,
                        )
                    elif st.button("New analysis", icon=":material/add:"):
                        st.session_state.analysis = session.fresh()
                        st.rerun()
    return policy, nav_slot


def _clear_warning() -> None:
    st.session_state.analysis.message = ""


def _switch_to_demo() -> None:
    st.session_state.analysis = st.session_state.analysis.fresh(mode=DEMO)


def _public_live_available(
    config: PublicLiveConfig | None, ledger: PublicLiveLedger | None
) -> bool:
    if config is None or ledger is None or not config.active():
        return False
    try:
        return all(ledger.remaining(config))
    except Exception:
        return False


def _fill(key: str, value: str) -> None:
    _clear_warning()
    st.session_state[key] = value


def _landing(
    session: AnalysisSession,
    policy: LiveWorkflow,
    *,
    public_config: PublicLiveConfig | None = None,
    public_ledger: PublicLiveLedger | None = None,
) -> tuple[str | None, Mode]:
    with st.container(key="welcome"):
        st.html('<div class="scout-orbit" aria-hidden="true"></div>')
        st.header("Who are you hiring for?", anchor=False)
        st.markdown("Explore hiring demand, salary ranges and skills for your next hire.")
    request_key = f"request-{session.form_id}"
    with st.container(key="composer"):
        request = st.chat_input("Describe the role and location…", key=request_key, max_chars=4000)
        if not session.public or _public_live_available(public_config, public_ledger):
            mode = st.radio(
                "Data mode",
                (DEMO, LIVE),
                index=1 if session.mode == LIVE else 0,
                horizontal=True,
                key=f"mode-{session.form_id}",
                on_change=_clear_warning,
                label_visibility="collapsed",
                format_func=lambda x: "Demo" if x == DEMO else "Live",
            )
        else:
            mode = DEMO
    if session.public:
        if not _public_live_available(public_config, public_ledger):
            st.caption("Live research is temporarily unavailable. Demo remains ready to explore.")
            mode = DEMO
        elif mode == LIVE:
            st.caption("Research current job postings")
            st.caption(
                "Live requests use external AI and job-search providers. "
                "Include job requirements only; "
                "leave out personal or confidential information."
            )
        else:
            st.caption("Explore sample data without API calls")
    if session.message:
        st.warning(session.message)
    if mode == LIVE and not session.public:
        if live_ready():
            st.warning(f"Send to use Gemini and up to {policy['http_budget']} Adzuna calls.")
        else:
            st.warning("Live providers aren’t configured. See Settings or switch to Demo.")
    with st.container(key="suggestions", gap="small"):
        st.caption("Try an example" if mode == LIVE else "Choose a demo to get started")
        with st.container(key="cards", horizontal=True):
            for i, (title, location, icon) in enumerate(PROMPTS):
                st.button(
                    f"**{title}**  \n{location}",
                    icon=f":material/{icon}:",
                    key=f"example-{i}-{session.form_id}",
                    on_click=_fill,
                    args=(request_key, EXAMPLES[i]),
                    width="stretch",
                )
    if mode == DEMO:
        with st.container(key="hint"):
            st.info("Synthetic demo · Fictional postings and employers · No live research")
    if session.public and session.phase == Phase.IDLE:
        with st.container(key="historical-briefs"):
            st.caption("Real-world historical results, separate from these synthetic examples:")
            left, right = st.columns(2)
            left.link_button(
                "Bangalore historical brief",
                "https://github.com/AbhishekTiwari14/talent-market-scout/blob/main/samples/clear/brief.md",
                width="content",
            )
            right.link_button(
                "Manchester historical brief",
                "https://github.com/AbhishekTiwari14/talent-market-scout/blob/main/samples/ambiguous/brief.md",
                width="content",
            )
    return request, mode


def _message(text: str, turn: int) -> None:
    with st.container(key="bubble-" + str(turn)):
        st.text(clean(text))


def _thread(session: AnalysisSession) -> None:
    if session.request:
        _message(session.request, 0)
    for turn, record in enumerate(session.dialogue, 1):
        with st.container(key=f"previous-{turn}"):
            st.markdown("**Scout**")
            for question in record["questions"]:
                st.text(clean(question))
        _message(record["answer"], turn)


def _clarify(
    session: AnalysisSession,
    *,
    public_config: PublicLiveConfig | None = None,
    public_ledger: PublicLiveLedger | None = None,
) -> tuple[str, str | None]:
    assert session.pending is not None
    question_id = session.pending["question_id"]
    key = f"answer-{session.form_id}-{session.clarification_round}"
    with st.container(key="ask"):
        st.subheader("Let’s narrow the search", anchor=False)
        for question in session.pending["questions"]:
            st.text(clean(question))
    if session.mode == DEMO:
        with st.container(key="replies", horizontal=True):
            for city in ("Austin", "statewide"):
                value = f"Software engineering, {city}"
                st.button(value, key=f"{key}-{city}", on_click=_fill, args=(key, value))
    with st.container(key="reply"):
        answer = st.chat_input("Reply to Scout…", key=key, max_chars=2000)
    if session.message:
        st.warning(session.message)
    if (
        session.public
        and session.mode == LIVE
        and not _public_live_available(public_config, public_ledger)
    ):
        st.button(
            "Switch to Demo",
            on_click=_switch_to_demo,
            icon=":material/science:",
        )
    return question_id, answer


def main(*, public: bool = False) -> None:
    st.set_page_config(page_title="Talent Market Scout", layout="wide")
    style = (UI / "scout.css").read_text(encoding="utf8")
    for asset in ("compass", "orbit", "waves"):
        data = b64encode((UI / f"{asset}.svg").read_bytes()).decode("ascii")
        style = style.replace(f"{asset}.svg", f"data:image/svg+xml;base64,{data}")
    st.html(f"<style>{style}</style>")

    def load_public_config() -> PublicLiveConfig | None:
        try:
            secrets = dict(st.secrets)
        except Exception:
            secrets = {}
        return public_live_config(secrets)

    public_config = load_public_config() if public else None
    public_ledger = None
    if public and public_config is not None:
        try:
            public_ledger = PublicLiveLedger()
        except Exception:
            public_config = None
    if "analysis" not in st.session_state:
        st.session_state.analysis = AnalysisSession(
            public=public,
            mode=LIVE if _public_live_available(public_config, public_ledger) else DEMO,
        )
    session: AnalysisSession = st.session_state.analysis
    if public:
        session.public = True
        if session.storage is None:
            session.__post_init__()
        if session.phase == Phase.IDLE and "mode-" + session.form_id not in st.session_state:
            session.mode = LIVE if _public_live_available(public_config, public_ledger) else DEMO
        if not _public_live_available(public_config, public_ledger):
            if session.phase == Phase.IDLE:
                session.mode = DEMO
    policy, nav_slot = _header(session)
    if session.phase == Phase.IDLE:
        home_slot = st.empty()
        workspace_slot = st.empty()
        with home_slot.container(), st.container(key="home"):
            request, mode = _landing(
                session,
                policy,
                public_config=public_config,
                public_ledger=public_ledger,
            )
        if request is not None:
            progress_state = ResearchProgressState()
            started = perf_counter()
            status_slot_ref: list[Any] = []

            def on_start() -> None:
                nav_slot.empty()
                home_slot.empty()
                with workspace_slot.container(), st.container(key="conversation"):
                    with st.container(key="mode"):
                        if session.mode == DEMO:
                            st.info("Synthetic demo · Fictional postings and employers")
                        else:
                            st.caption(
                                "Live market research · bounded public sample · "
                                "current job postings"
                            )
                    _message(session.request, 0)
                    status_slot_ref.append(_render_research_card(progress_state))

            def on_progress(event: ProgressEvent) -> None:
                progress_state.apply(event, elapsed_seconds=round(perf_counter() - started))
                if status_slot_ref:
                    _render_research_status(status_slot_ref[0], progress_state)

            if session.public:
                session.begin(
                    request,
                    mode,
                    policy,
                    hosted_config=public_config,
                    ledger=public_ledger,
                    load_hosted_config=load_public_config,
                    on_start=on_start,
                    on_progress=on_progress,
                )
            else:
                session.begin(
                    request,
                    mode,
                    policy,
                    on_start=on_start,
                    on_progress=on_progress,
                )
            st.rerun()
        return
    with st.container(key="conversation"):
        with st.container(key="mode"):
            if session.mode == DEMO:
                st.info("Synthetic demo · Fictional postings and employers")
            else:
                st.caption("Live market research · bounded public sample · current job postings")
        _thread(session)
        if session.phase == Phase.WAITING:
            clarify_slot = st.empty()
            resume_slot = st.empty()
            details_slot = st.empty()
            with clarify_slot.container():
                question_id, answer = _clarify(
                    session,
                    public_config=public_config,
                    public_ledger=public_ledger,
                )
            with details_slot.container():
                show_run_details(session)
            if answer is not None:
                progress_state = ResearchProgressState(label="Reviewing your clarification…")
                started = perf_counter()
                status_slot_ref = []
                turn_index = len(session.dialogue) + 1

                def on_resume_start() -> None:
                    nav_slot.empty()
                    clarify_slot.empty()
                    details_slot.empty()
                    with resume_slot.container():
                        _message(answer.strip(), turn_index)
                        status_slot_ref.append(_render_research_card(progress_state))

                def on_resume_progress(event: ProgressEvent) -> None:
                    progress_state.apply(event, elapsed_seconds=round(perf_counter() - started))
                    if status_slot_ref:
                        _render_research_status(status_slot_ref[0], progress_state)

                session.answer(
                    question_id,
                    answer,
                    hosted_config=public_config,
                    ledger=public_ledger,
                    load_hosted_config=load_public_config,
                    on_start=on_resume_start,
                    on_progress=on_resume_progress,
                )
                st.rerun()
            return
        if session.brief:
            show_brief(session, session.brief)
        elif session.phase == Phase.PROCESSING:
            _render_research_card(ResearchProgressState())
        else:
            st.header(
                "More information needed"
                if session.phase == Phase.UNRESOLVED
                else "Brief unavailable"
            )
            st.text(clean(session.message))
            if session.public and session.mode == LIVE:
                st.button(
                    "Switch to Demo",
                    on_click=_switch_to_demo,
                    icon=":material/science:",
                )
            if session.phase == Phase.UNRESOLVED and session.mode == DEMO:
                st.caption("Restart with Engineer, Texas and clarify the scope.")
        show_run_details(session)


if __name__ == "__main__":
    main()

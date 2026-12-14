"""Conversation and report workspace. Launch with streamlit run src/scout/app.py."""

from base64 import b64encode
from collections.abc import Callable
from pathlib import Path

import streamlit as st

from scout.app_results import show_brief, show_run_details
from scout.app_session import DEFAULT_POLICY, DEMO, LIVE, AnalysisSession, Phase, live_ready
from scout.brief import clean
from scout.brief_export import markdown_text
from scout.demo import EXAMPLES
from scout.graph import LiveWorkflow
from scout.public_live import PublicLiveConfig, PublicLiveLedger, public_live_config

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


def _header(session: AnalysisSession) -> LiveWorkflow:
    recent: list[AnalysisSession] = st.session_state.setdefault("recent", [])
    if session.brief and all(item.thread_id != session.thread_id for item in recent):
        recent.insert(0, session)
        del recent[5:]
    policy = DEFAULT_POLICY.copy()
    with st.container(key="topbar", horizontal=True, vertical_alignment="center", gap="small"):
        st.title("Talent Market Scout", anchor=False)
        if session.phase == Phase.IDLE or session.brief:
            with st.popover("History", icon=":material/history:", key=f"history-{session.form_id}"):
                st.subheader("Recent briefs", anchor=False)
                st.caption("Up to five finished briefs from this tab. Refreshing clears this list.")
                if not recent:
                    st.write("Your first brief will appear here.")
                for item in recent:
                    assert item.brief is not None
                    market = item.brief
                    label = f"{market.role} · {market.location or market.country}"
                    if st.button(markdown_text(label), key=f"open-{item.form_id}", width="stretch"):
                        st.session_state.analysis = item
                        st.rerun()
                    st.caption(f"{item.mode} · {market.run_notes.counts.relevant} matching ads")
        if session.phase == Phase.IDLE and not session.public:
            policy = _advanced(
                session.form_id,
                st.session_state.get(f"mode-{session.form_id}", session.mode) == LIVE,
            )
        elif st.button("New analysis", icon=":material/add:"):
            st.session_state.analysis = session.fresh()
            st.rerun()
    return policy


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
    load_public_config: Callable[[], PublicLiveConfig | None] | None = None,
) -> None:
    progress = st.empty()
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
    if request is not None:
        with progress.container(), st.spinner("Researching your hiring request…", show_time=True):
            if session.public:
                session.begin(
                    request,
                    mode,
                    policy,
                    hosted_config=public_config,
                    ledger=public_ledger,
                    load_hosted_config=load_public_config,
                )
            else:
                session.begin(request, mode, policy)
        st.rerun()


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
    load_public_config: Callable[[], PublicLiveConfig | None] | None = None,
) -> None:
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
    if answer is not None:
        with st.spinner("Continuing the analysis…", show_time=True):
            session.answer(
                question_id,
                answer,
                hosted_config=public_config,
                ledger=public_ledger,
                load_hosted_config=load_public_config,
            )
        st.rerun()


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
    policy = _header(session)
    if session.phase == Phase.IDLE:
        with st.container(key="home"):
            _landing(
                session,
                policy,
                public_config=public_config,
                public_ledger=public_ledger,
                load_public_config=load_public_config,
            )
        return
    with st.container(key="conversation"):
        with st.container(key="mode"):
            if session.mode == DEMO:
                st.info("Synthetic demo · Fictional postings and employers")
            else:
                st.caption("Live market research · bounded public sample · current job postings")
        _thread(session)
        if session.phase == Phase.WAITING:
            _clarify(
                session,
                public_config=public_config,
                public_ledger=public_ledger,
                load_public_config=load_public_config,
            )
        elif session.brief:
            show_brief(session, session.brief)
        elif session.phase == Phase.PROCESSING:
            st.info("Analysis is in progress.")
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

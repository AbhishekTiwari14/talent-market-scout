Use when changing Scout graph routing, interrupts, checkpoints or UI resume behavior.

- Identify node inputs, partial writes and route conditions first. Keep decisions in StateGraph. Inject models, tools, clock and saver. Never checkpoint credentials.
- Prepare question payloads in a prior node. The dedicated interrupt node must be replay-safe. Use the same configurable thread_id and Command(resume=...). Guard against stale submissions and cross-session state.
- Exercise both branches and assert the node trace, external call counts and termination. Reopen SQLite across a restart. For Send, test deterministic merging, replay and out-of-order completion. Avoid a second orchestration path in the UI.

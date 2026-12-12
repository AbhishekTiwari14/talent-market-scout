Use when implementing or testing Scout jobs tools, live provider checks and bounded broadening.

- Use real LangChain @tool and bind_tools. Execute validated calls emitted by the model. Separate schema generation and tool selection. The model controls semantic search arguments, Python controls limits and credentials.
- Assert valid country, title, scope, time and target. Never let broadening silently alter user constraints. Track signatures, page counts and the two-retry limit separately from transport retries.
- Use a stub model and HTTPX MockTransport by default. Live checks are opt-in. Log only sanitized diagnostics. Compare 0 results to a provider failure and low relevance. Never derive real samples from mocks.

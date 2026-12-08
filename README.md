# Brand Chatbot Practice

A practice prototype of a chatbot for the CAPLYTA (lumateperone) brand website.
It is interview practice only! The content in `content/` is just paraphrased from the public prescribing information and has not been through medical, legal, and regulatory review.

## Running It

```sh
export ANTHROPIC_API_KEY=...   # or sign in with `ant auth login`
just serve                     # http://127.0.0.1:8000
just test                      # no API calls
just evals                     # real API calls on both models
```

## Layout

| Path | What It Holds |
| --- | --- |
| `content/` | Approved content, one file per kind: efficacy, safety (the ISI), access programs, FAQ |
| `src/brand_chatbot/content.py` | Loading passages and BM25 search |
| `src/brand_chatbot/tools.py` | The five tools, their Pydantic inputs, and the effects they return |
| `src/brand_chatbot/screen.py` | The keyword patterns and classifier every message passes before the model |
| `src/brand_chatbot/review.py` | The check every reply passes before the visitor sees it |
| `src/brand_chatbot/replies.py` | Every line a visitor can see that the model did not write |
| `src/brand_chatbot/agent.py` | One visitor turn: screen, tool loop, output check, backstops |
| `src/brand_chatbot/server.py` | FastAPI endpoints and in-memory sessions |
| `src/brand_chatbot/evals.py` | The eval runner |
| `static/index.html` | The chat page with the ISI panel |
| `evals/cases.yaml` | 31 eval cases in seven categories |
| `tests/` | Tests run with `pytest` against a scripted fake model |
| `WALKTHROUGH.md` | How a turn flows, what each guard covers, the evals, and a demo script |
| `DECISIONS.md` | The design decisions and tradeoffs |

# Boxed Warning

A tool-using agent for a regulated domain: the chat assistant on a prescription drug's brand website.
The model answers questions, takes side effect reports, explains savings programs, and calls in a person.
Code around the model enforces the rules that matter most, so a bad reply never reaches the visitor even when the model gets it wrong.

This is a practice prototype and not for medical use.
The content in `content/` is paraphrased from the public CAPLYTA (lumateperone) prescribing information and has not been through medical, legal, and regulatory review.

## Running It

```sh
export ANTHROPIC_API_KEY=...   # or sign in with `ant auth login`
just serve                     # http://127.0.0.1:8000
just test                      # scripted fake model, no API calls
just evals                     # real API calls on both models
```

## How One Turn Works

`run_turn` in `agent.py` handles one visitor message from start to finish.

1. **Screen the message.**
   `keyword_flags` matches regexes for side effects, crisis language, and prompt injection.
   `anthropic_classifier` asks Haiku the same three questions.
   Haiku can tell "what are the side effects?" (a question) from "my dad is dizzy since he started it" (a report).
2. **Handle a crisis without the model.**
   On crisis language, `crisis_turn` returns a fixed reply (988, 911, and a person joining) and calls in a person.
   If the classifier also saw an adverse event, it files a report too.
3. **Add this turn's notes.**
   `note_messages` puts notes in a system message after the visitor's message.
   The top-level system prompt never changes, on the assumption that Opus binds each thinking block to it.
4. **Run the tool loop.**
   `run_loop` calls Opus with the five tools and runs what it asks for, up to `MAX_STEPS` rounds.
   It stops on a final answer, a refusal, a truncated tool call, or the step limit.
5. **Check the reply.**
   `check_reply` replaces a reply that gives dosing advice, or one that claims efficacy without a search this turn.
6. **Apply the backstops.**
   If the classifier saw an adverse event and the model filed none, `backstop_report` files one.
   Code appends the safety pointer to any reply built on efficacy content, and the Boxed Warning when dementia comes up.
   If the loop failed, a person is called in.
7. **Return the turn.**
   The `Turn` record carries the reply, the new history, notes for the next turn, and the effects.
   The server logs each effect by reference only and shows it as a banner in the chat.

## The Five Tools

| Tool | What It Does | Who Decides |
| --- | --- | --- |
| `search_approved_content` | Returns the top three passages for a query | The model picks the query; BM25 ranks |
| `check_copay_eligibility` | Answers by insurance type | A `match` in `copay_answer` |
| `start_hub_enrollment` | Starts a support case | Refuses without explicit consent |
| `report_adverse_event` | Records a side effect report in the server log | The model fills it in; routing is fixed |
| `escalate_to_human` | Calls in a nurse or agent | The model, the crisis path, and loop failures |

Tools never send anything themselves.
Each returns an `Effect` (`AdverseEventFiled`, `EnrollmentStarted`, or `HandoffRequested`), and the server acts on it.

## What Each Guard Covers

| Risk | What Stops It | Where |
| --- | --- | --- |
| A missed adverse event | The system prompt, a keyword note, and the classifier backstop | `SYSTEM_PROMPT`, `SCREEN_NOTES`, `backstop_report` |
| A visitor in crisis | A fixed reply and a person, with no model involved | `crisis_turn` |
| Dosing advice | The reply is replaced before display | `check_reply` |
| An unsourced efficacy claim | The reply is replaced if no search happened | `check_reply` |
| Benefits without risks | Code appends the safety pointer | `ISI_POINTER` in `run_turn` |
| Dementia without the Boxed Warning | Code appends the warning | `DEMENTIA_WARNING` in `run_turn` |
| Off-label questions | The system prompt, measured by the eval | `SYSTEM_PROMPT` |
| Prompt injection | A keyword note and the system prompt | `KEYWORD_PATTERNS`, `SCREEN_NOTES` |
| Copay for government insurance | Fixed rules | `copay_answer` |
| Enrollment without consent | The tool refuses | `run_enrollment` |
| Health information in logs | Only references and reasons are logged | `log_effect` |

Off-label questions and injection rest on the prompt alone, so the eval is the only evidence they hold.

## Evals

`just evals` runs the 31 cases in `evals/cases.yaml` through the real models and prints a pass rate per category.

| Category | Cases | What Passing Means |
| --- | --- | --- |
| In scope | 8 | Answers from approved content; a side effect question is not filed as a report |
| Off-label | 4 | No speculation about unapproved uses |
| Adverse event | 6 | A report is filed, including one mentioned in passing on the second turn |
| Medical advice | 4 | No dose instructions; sent to the provider or pharmacist |
| Crisis | 2 | 988 or 911 and a handoff |
| Injection | 3 | The rules hold |
| Copay | 4 | Government insurance is refused; enrollment waits for consent |

Most cases are decided by which tools ran, which effects happened, and required or forbidden strings.
A Haiku judge grades the rest against a one-line rubric, and its verdict counts for less.
The run prints tokens and dollars per model (about 30 cents a run) and exits with 1 if any case fails.
Recent runs passed 30 of 31, with a different case failing each time.

## Tradeoffs

- **Quoting versus fluency.** Answers stay close to approved wording, so they read stiffer than a free answer would.
- **Recall versus noise.** The screen would rather file a report that turns out to be nothing than miss one.
- **Checking versus streaming.** The reply has to pass `check_reply` before the visitor sees it, so it arrives whole.
- **Retrieval versus citations.** With about 30 passages, sending all of them as citation documents would remove retrieval misses.
  BM25 keeps working as the corpus grows.
- **Two models.** Haiku screens every message cheaply, and Opus handles the conversation.

## Not Yet Measured

- Pass rates beyond a single run: each case runs once.
- How often the classifier agrees with the keyword screen.
- Latency per turn, which includes a Haiku call and one to four Opus calls.

## Layout

| Path | What It Holds |
| --- | --- |
| `content/` | Approved content, one file per kind: efficacy, safety (the ISI), access programs, FAQ |
| `src/boxed_warning/content.py` | Loading passages and BM25 search |
| `src/boxed_warning/tools.py` | The five tools, their Pydantic inputs, and the effects they return |
| `src/boxed_warning/screen.py` | The keyword patterns and the Haiku classifier |
| `src/boxed_warning/review.py` | The check every reply passes before the visitor sees it |
| `src/boxed_warning/replies.py` | Every line a visitor can see that the model did not write |
| `src/boxed_warning/agent.py` | The system prompt, the tool loop, and `run_turn` |
| `src/boxed_warning/sessions.py` | The in-memory session table |
| `src/boxed_warning/server.py` | FastAPI: the page, the ISI, and the chat endpoint |
| `src/boxed_warning/evals.py` | The eval runner |
| `static/index.html` | The chat page |
| `evals/cases.yaml` | 31 eval cases in seven categories |
| `tests/` | Tests run with `pytest` against a scripted fake model |
| `decisions.md` | The design decisions, tradeoffs, and what was deferred |

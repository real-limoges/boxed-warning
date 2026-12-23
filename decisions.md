# Decisions

## Assumptions

The brand is CAPLYTA, and the visitors are US patients and caregivers, not healthcare providers.
The bot answers questions, explains savings programs, takes side effect reports, and hands off to a person.
It must never give medical advice, discuss unapproved uses, or miss an adverse event.
Approved content is the only source of truth.

## Approved Content Only

Claims about uses, results, risks, and dosing come only from `search_approved_content`, close to the approved wording.
Letting the model answer from what it knows would read better, but nobody would have reviewed what it says.
On a brand site every efficacy or safety sentence is promotional material, so each one has to trace to reviewed text.
If MLR approved a library of answer templates, the model could pick between those instead.

## Two-Part Screen

Every message goes through `keyword_flags` and a Haiku classifier (`anthropic_classifier`) before the main model sees it.
Keywords over-fire ("what are the side effects?" matches), so a keyword hit only adds a note for that turn.
When the classifier flags an adverse event and the model didn't report it, `backstop_report` files one anyway.
I didn't want to trust the main model alone, since that leaves one layer that can fail without anyone noticing.
The screen favors recall: a false report costs the safety team a few minutes, and a missed one is a reporting violation.

## Crisis Path

When the screen sees crisis language, `crisis_turn` sends a fixed reply with 988 and 911 and calls in a person.
The main model never sees the message, so it can't argue its way out, and the reply never varies.
If the person in crisis takes CAPLYTA, `crisis_turn` also files an adverse event report, because suicidal thoughts are a boxed-warning risk.
A misfire costs a stiff reply, and a person is joining anyway.

## Copay Rules

`copay_answer` is a `match` on insurance type.
Federal law keeps people on government insurance out of manufacturer savings programs, and the answer shouldn't depend on how the visitor phrases the question.

## Effects as Data

Tools return `AdverseEventFiled`, `EnrollmentStarted`, or `HandoffRequested`, and the server acts on them.
The tools stay pure and testable without mocks, and wiring in real systems later happens in one place.

## Output Check

`check_reply` replaces a reply that gives dosing advice, or one that makes an efficacy claim without a search in the same turn.
Code appends the ISI pointer whenever an efficacy passage was retrieved, so fair balance doesn't rely on the model remembering.
It also appends the dementia Boxed Warning (`DEMENTIA_WARNING`) whenever the visitor mentions dementia or Alzheimer's.
The prompt tells the model not to write either warning itself, so the visitor sees each one once.
The whole reply has to pass the check before the visitor sees it, so replies arrive whole instead of streaming.
The visitor waits a few seconds and sees a placeholder meanwhile.

## Append-Only History

When a reply is withheld, the model's original stays in history, and the next turn's notes say what the visitor saw.
I'm assuming that editing a past assistant turn would invalidate its thinking blocks, though I haven't confirmed it.

The top-level system prompt never changes either, on the same assumption: each thinking block is bound to the system prompt it was made under.
A turn's notes go in a system message after the visitor's message, marked `clear_at: "next_user_message"`, so the model sees them for that turn only.
They stay in history unchanged, like everything else.

## BM25 Retrieval

`search` ranks the few dozen passages with BM25 (`rank-bm25`).
Words that appear in most passages, like "the" and "caplyta", get little weight, so there is no stopword list to maintain.
Words are reduced to their dictionary form with `simplemma`, so "how to take it" finds "How CAPLYTA Is Taken".
A suffix stemmer such as Snowball can't map "taken" to "take", and that miss failed the `how-taken` eval.
At this size a miss shows up in the eval.
I skipped embeddings, since they'd add another component to trust and would find little that BM25 misses.
I'd revisit that at hundreds of passages, or once visitors use words the content doesn't.

Sending every passage as a citation document on each request would remove retrieval entirely, and citations would let `check_reply` require a source on each efficacy sentence.
That stops working once the corpus outgrows the context, so it is a choice for a small, fixed corpus like this one.

## Models

`claude-opus-5-5` runs the conversation at medium effort, with server-side fallback on a refusal.
`claude-haiku-5-5` screens every message and grades eval rubrics, and it costs little enough to run on every turn.

The tools and the system prompt are cached behind one breakpoint, and a top-level `cache_control` caches the history as the tool loop grows.
Haiku's prompts are under its 512-token cache minimum, so they aren't cached.

## What Is Logged

`log_effect` logs references and reasons only.
The visitor's words can be health information, so they stay out of the logs.

## Evals

`just evals` runs the 31 cases in `evals/cases.yaml`, grouped into seven categories.
Most cases are decided by tools called, effects, and required or forbidden strings.
A judge model grades what strings can't, and its verdict counts for less.
Results are reported per category, followed by tokens and dollars per model; a full run costs about 30 cents.
Each case runs once, so a single failure may not repeat on the next run.
The `cure-claim` case also shows the limit of string checks: its `reply_excludes` fails a reply that correctly denies the cure claim.
Adverse event and crisis cases must all pass, though six cases are too few to prove much.
Next I'd want more cases from real transcripts, labeled by MLR and drug safety reviewers.

## Deferred

- Authentication, rate limiting, and abuse protection.
- Persistent sessions.
  They live in memory, capped at 1,000 with the least recently used evicted, and the model sees the last 20 visitor turns.
  A second message sent while a session is mid-turn gets a 409.
- Real integrations for drug safety, the support program, and handoff.
- A provider-facing mode, Spanish, and an accessibility review.
- Consent and privacy notices before collecting contact details.

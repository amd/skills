---
name: lemonade-router-builder
description: >-
  Turns a natural-language description of routing intent into a valid Lemonade
  `collection.router` policy JSON. The skill generates and validates the JSON
  only - it does not register it or call the live server.
  Use when the user wants to route requests between models ("route sensitive
  queries to X and everything else to Y"), generate a router/hybrid-router
  config or policy, author a collection.router JSON, split traffic between a
  small local model and a big/cloud model, add PII/jailbreak/topic classifiers
  to routing, route on a yes/no or graded question about the prompt using a
  decision model, route to the cheapest model by price, escalate a long or
  stalled agent conversation (turn count, tool-error streak) to a bigger model,
  or mentions Lemonade Router, routing rules, routing.router, cost_select,
  candidates/default_model, keywords_any, semantic_similarity, zero_shot,
  systemone, min_turns, decision models (Laya, Julia-1, d3), or LLM-as-router.
  Fills every field the user did not specify with safe defaults.
---

# Lemonade Router Config Generator

Generate a **`collection.router` policy JSON** from a plain-English description
of how requests should be routed. The skill produces and validates the JSON
only - it does not call the live server, register the policy, or run requests
through it. The JSON is accepted by the strict server-side parser on the first
try and stays editable in the desktop app's Hybrid Router editor - except
policies using any of the features in Step 8's JSON-only list, which the
editor can't import yet (tell the user when you generate one).

## Prerequisites

- **Python 3** for the bundled validator (`scripts/validate.py`, no packages).
  No server or GPU is needed to author; registering needs Lemonade Server
  v11.5.0+. `min_total_chars` needs v11.8.0+; `min_turns`, `metadata`
  `gte`/`lte`, `cost` and `cost_select` need **v2026.51.0+** - mention it
  when you use them.

The router picks one **candidate** model per request. Two authoring modes
exist, and choosing the right one is the first decision:

| Mode | JSON shape | When |
|------|-----------|------|
| **LLM-as-router** | `routing.router` `{"type": "llm", ...}` | The user describes intent only by *meaning* ("sensitive", "hard questions", "creative writing") with no concrete signals. A small LLM reads each prompt and picks the candidate. |
| **Cost-select** | `routing.router` `{"type": "cost_select"}` | Price is the user's only criterion ("always use the cheapest"). |
| **Rules** | `routing.rules` (+ optional `routing.classifiers`) | The user names any concrete signal: keywords, regex, length, conversation turns, tools, images, metadata, PII/topic classifiers, thresholds, "first match", fallback logic - including "cheapest, **but** ..." (a `cost` classifier). Deterministic, no extra LLM call for simple conditions. |

`routing.router` is **mutually exclusive** with `routing.rules` and
`routing.classifiers` - never emit both.

## Step 1 - Extract from the user's words

- **Candidates**: the models that may *answer* requests. Verbatim model names
  (e.g. `Gemma-3-4b-it-GGUF`). If the user names none, ask - never invent
  model names. `lemonade list` or `GET /api/v1/models` shows what's available.
  A name the user *did* give may still not exist on the target host - the
  offline validator can't check that (Step 8b closes the gap).
- **Default / fallback**: which candidate gets everything that matches nothing.
  If unstated, use the model the user framed as "local", "small", or "safe";
  otherwise the first candidate mentioned.
- **Signals**: every condition mentioned (keywords, patterns, length, images,
  tools, topics, PII, safety) and which model each one routes to.
- **Classifier models**: models named for *detection* rather than answering
  (BERT-style encoders, embedding models, zero-shot routers, decision models,
  an LLM used as judge). Pick the classifier **type** from the table in
  Step 5 - the model's kind decides which types it can back.

## Step 2 - Scaffold

Always exactly this envelope (the parser rejects unknown or missing keys):

```json
{
  "version": "1",
  "model_name": "user.MyHybridRouter",
  "recipe": "collection.router",
  "components": [],
  "routing": { }
}
```

- `version` is the literal string `"1"`.
- `model_name` must start with `user.`; slug from the user's description if
  they gave a name (`user.<Name>` using only `[A-Za-z0-9._-]`). If they didn't
  name it, derive one from context instead of a fixed literal - e.g.
  `user.<slug-of-default-candidate>-Router` - so two different policies don't
  collide by default. **`/pull` is idempotent per `model_name`: registering a
  second policy under the same name silently overwrites the first.** If this
  conversation already produced an unnamed router, don't reuse the same
  derived name for the next one - ask, or pick a visibly different name.

## Step 3 - Candidates and default

```json
"candidates": ["<answering models>"],
"default_model": "<one of candidates>"
```

`default_model` MUST be listed in `candidates`. Candidates should be
chat-capable LLMs - not embedding, classification, or image models.

## Step 4 - Mode A: LLM-as-router

```json
"router": {
  "type": "llm",
  "model": "<small chat LLM>",
  "prompt": "You route user requests to the best model. <one sentence per candidate: when to pick it, using the exact model name>."
}
```

- `model` defaults to the **most capable candidate** (a weak judge silently
  misroutes every request); say so in your reply. Use a separate judge model
  only if the user names one. If routing still falls back to `default_model`
  after the prompt is right, the fix is a stronger `router.model`.
- **Write intent only.** The engine appends its own JSON reply contract; a
  prompt saying "pick X", "reply with the model name" or "output ..." makes
  weaker judges answer a bare string that fails to parse, and every request
  silently falls back to `default_model`.

  **Bad**: `"Pick Qwen3.5-9B-GGUF for sensitive queries, pick Qwen3.5-9B-NoThinking for everything else."`
  **Good**: `"Route to Qwen3.5-9B-GGUF when the request appears sensitive or contains personal information. Route to Qwen3.5-9B-NoThinking for all other requests."`
- `routing` holds exactly `candidates`, `default_model`, `router` - never
  `rules` or `classifiers`.

### Step 4b - Mode A': cost-select

`"router": { "type": "cost_select" }` (v2026.51.0+ - say so) - nothing else (`model`/`prompt` are
rejected). Routes each request to the cheapest candidate, list the preferred
one first (it wins ties). It ignores images, tools and the prompt and can't
take guard rules; if the user wants any ("cheapest, but secrets stay local"),
use Mode B with a `cost` classifier (Step 5).

**Prices live on the candidates' model entries, not in the policy** - cloud
models get them from the provider; built-in local models have none unless
re-registered with `cost_tier: "free"` or `cost_*_per_million`. Unpriced
candidates are skipped; if none is priced, everything goes to
`default_model`. Always tell the user this (the validator's `cost_metadata`
warning is the reminder). Details: `reference.md` → cost.

## Step 5 - Mode B: classifiers

Only declare classifiers the rules actually reference. Choose the type from
what the user describes:

| User describes | Type | Model kind (checked at `/pull`) |
|---|---|---|
| A fixed-label detector (PII, phishing, jailbreak encoder) | `classifier` | onnxruntime sequence/token classifier, e.g. `Bert-Phishing-ONNX` |
| Topics/categories named in words, no example phrases ("coding vs chit-chat") | `zero_shot` | zero-shot router `LFM2.5-Encoder-350M-Prompt-Router-ONNX`, or a decision model |
| A question about the prompt: yes/no ("is the customer angry?"), graded ("how urgent?"), or options with their own descriptions | `systemone` | decision model: `Laya-GGUF`, `Julia-1-GGUF` (CPU/GPU), `d3-lite/nano/mini/turbo/ultra-FLM` (NPU) |
| Concepts with example phrases | `semantic_similarity` | embedding model, e.g. `nomic-embed-text-v1-GGUF` |
| A judgment that needs reasoning or a rationale | `llm` | chat LLM |
| "The cheapest of these" combined with other conditions | `cost` | **no model** - ranks its `labels` (candidate names) by price |

`zero_shot` and `systemone` are the cheap model-backed options: one forward
pass, no generation, no reply-format failure mode. Prefer them over `llm` for
plain topic or yes/no routing when the user hasn't named a chat judge. If the
user asks for one but names no model, use the registry model from the table
(`LFM2.5-Encoder-350M-Prompt-Router-ONNX` for `zero_shot`, `Laya-GGUF` for
`systemone`; a `d3-*-FLM` model when they mention the NPU) and say so.

```json
{ "id": "clf-1", "type": "classifier", "model": "<classification model>",
  "labels": ["PII", "Jailbreak"], "default_label": "PII", "on_error": "match_false" }

{ "id": "clf-2", "type": "zero_shot", "model": "LFM2.5-Encoder-350M-Prompt-Router-ONNX",
  "labels": ["everyday chit-chat", "hard reasoning or coding"], "on_error": "match_false" }

{ "id": "clf-3", "type": "systemone", "model": "Laya-GGUF",
  "question": { "type": "choice", "instructions": "Which team should handle this?",
                "criteria": ["billing", {"shipping": "where an order is"}, "technical"] },
  "default_label": "billing", "on_error": "match_false" }

{ "id": "clf-4", "type": "semantic_similarity", "model": "<embedding model>",
  "reference_phrases": { "shopping": ["I want to shop for pants", "add to cart"] },
  "default_label": "shopping", "on_error": "match_false" }

{ "id": "clf-5", "type": "llm", "model": "<chat LLM>",
  "prompt": "Classify the request into only labels SAFE, RISKY",
  "labels": ["SAFE", "RISKY"], "default_label": "SAFE", "on_error": "match_false" }

{ "id": "clf-6", "type": "cost", "labels": ["<candidate A>", "<candidate B>"] }
```

The validator enforces the required/rejected fields per type. What it can't
check:

- `classifier`: `labels` must match the model's real output labels - a
  mismatch silently scores `0.0` forever. For a chat LLM as judge use `llm`.
- `semantic_similarity`: concept names are the labels; give 3–5 varied
  phrases per concept when inventing them.
- `llm`: same rule as Step 4 - describe what makes a request belong to each
  label, never the reply format.
- `zero_shot`: **you** write the labels and they are sent to the model, so
  word them as descriptive phrases (`"hard reasoning or coding"`, not
  `"LABEL_1"`).
- `systemone`: the labels are the question's options. `choice` → `criteria`
  is an **array** of names / `{name: description}`; `noul` → labels `"true"` /
  `"false"`; `score` → 2–10 levels lowest first, one label per level (use
  `any` over levels for "this level or higher"). Phrase `instructions` as the
  question itself.
- `on_truncation`: omit for topic routing. For a **privacy rule** routing to a
  local model, use `"on_truncation": "fail"` + `"on_error": "match_true"`
  and keep that rule above every cloud rule.
- `cost`: `labels` are candidate names, no model. Write one rule per label
  routing to that same candidate (`examples.md` #10). Same price caveat as
  Step 4b.
  Set `default_model` to one of the labels (the local one): when nothing is
  priced, every non-guarded request lands there.
- Defaults: `id` = `clf-N`; `on_error` = `"match_false"` (fail-open; use
  `"match_true"` only for fail-closed safety); `default_label` = first label.

## Step 6 - Mode B: rules

```json
"rules": [
  { "id": "rule-1", "match": { ... }, "route_to": "<candidate>",
    "outputs": { "reason": "<optional free-form>" } }
]
```

- **Order matters - first match wins.** Put the most specific /
  privacy-critical rules first (a "sensitive stays local" rule must precede a
  "code goes to the big model" rule, or coding prompts with PII leak).
- `route_to` MUST be a candidate. `id` uses only `[A-Za-z0-9._-]`; default
  `rule-1`, `rule-2`, ….
- No rule for the "everything else" case - that is `default_model`.

**Match conditions** - combine with `all` (AND), `any` (OR), `not`; one
condition per leaf object; nesting is allowed:

| Leaf | Example | Notes |
|------|---------|-------|
| `keywords_any` / `keywords_all` | `{ "keywords_any": ["SSN", "Email"] }` | case-insensitive substring - `"hi"` matches inside `"this"`, `"shipping"`, `"high"`, etc. Use `regex` with `\b...\b` when word-boundary precision is needed |
| `regex` | `{ "regex": "\\b\\d{3}-?\\d{2}-?\\d{4}\\b" }` | ECMAScript flavor |
| `min_chars` / `max_chars` | `{ "min_chars": 4000 }` | length of the **latest user turn**, UTF-8 bytes, non-negative integer |
| `min_total_chars` / `max_total_chars` | `{ "min_total_chars": 60000 }` | length of **all** text in the request (every message, every role), UTF-8 bytes; use for "long conversation" rules - `min_chars` sees only the last turn. ~4 bytes per token. v11.8.0+; not editable in the desktop UI |
| `min_turns` / `max_turns` | `{ "min_turns": 8 }` | count of `role:"user"` messages, inclusive. Tool calls/results don't count, so for agent steps use `metadata` `gte` |
| `has_tools` / `has_images` | `{ "has_images": true }` | booleans |
| `classifier` | `{ "classifier": "clf-1", "label": "PII", "min_score": 0.5 }` | band test; `min_score`/`max_score` in [0,1]; default `min_score` 0.5; omit `label` only if the classifier has `default_label` |
| `metadata` | `{ "metadata": { "key": "consent", "equals": "denied" } }` | exactly one of `equals` / `any` / `exists` / `gte` / `lte`; only when the user asks for metadata routing. `gte`/`lte` take a JSON **number** in the policy (`{"key": "tool_error_streak", "gte": 2}`); the caller's request sends the value as a **string** (`"metadata": {"tool_error_streak": "3"}`) - a JSON number there never matches |

## Step 7 - Components

`components` = union of: all `candidates` + every classifier `model` + the
`router.model` (Mode A). Deduplicate, keep order stable. The parser rejects
any referenced model that is not declared here.

## Step 8 - Validate and output curl commands

These two actions are a single mandatory step. Do not stop between them.

**Write the policy to `router.json` in the user's current working directory**
(unless they named another path) - never inside this skill's folder. Do not
`cd` into the skill folder; call the validator by its path instead.

**8a. Run the offline validator** before presenting anything to the user,
from the working directory, with `<skill-dir>` = the folder holding this
`SKILL.md`:

```bash
python <skill-dir>/scripts/validate.py router.json    # Windows
python3 <skill-dir>/scripts/validate.py router.json   # macOS/Linux
```

It exits 0 with `"ready": true` when there are no errors. If it reports
errors, fix the JSON and re-run. Do not present a policy that fails this
check.

If it rejects a field the user's server supports, the bundled schema is
stale: run `python <skill-dir>/scripts/sync_schema.py --ref <server tag>` and
re-validate.

**If the policy uses any of the following, your reply to the user must say
in plain words that the desktop app's Hybrid Router editor cannot import this
policy** - it is JSON-only, so register it with `/pull` and edit the file
directly. This is mandatory; don't leave it to the reference docs.

`zero_shot` / `systemone` / `cost` classifiers, `on_truncation`,
`cost_select`, `min_turns` / `max_turns`, `min_total_chars` /
`max_total_chars`, or `metadata` `gte` / `lte`.

**8b. Immediately after validation passes, print these curl commands**
as plain text for the user to copy and run. This is not optional. Fill in
`<model-id>` and `<model_name>` from the policy, and a short `<test prompt>`
that should hit the first rule. Do not execute these with Bash or any tool —
print them as text only.

The validator can't see which models exist on the host: run #1 for every
model before #2, or `/pull` 400s. #0 is the server's own parser.

```bash
# 0. Parse and test the policy on the server itself, without registering it
curl -X POST http://localhost:13305/api/v1/routing/validate \
     -H "Content-Type: application/json" \
     -d '{"policy": <contents of router.json>, "prompt": "<test prompt>"}'

# 1. Check a model exists before registering
#    (cost_select / cost: the response must show cost_* fields or cost_tier)
curl http://localhost:13305/api/v1/models/<model-id>

# 1b. zero_shot / systemone only: score the test prompt against the exact
#     labels or question first - the wording decides the scores. On
#     /v1/systemone a choice question's criteria is an OBJECT {"opt": null, ...}
#     (the reverse of the policy, which needs an array).
curl -X POST http://localhost:13305/api/v1/classify \
     -H "Content-Type: application/json" \
     -d '{"model": "<zero_shot model>", "input": "<test prompt>", "labels": [<labels>]}'
curl -X POST http://localhost:13305/api/v1/systemone \
     -H "Content-Type: application/json" \
     -d '{"model": "<decision model>", "state": "<test prompt>",
          "questions": {"q": <question>}}'

# 2. Register the policy (idempotent - re-POST to update)
curl -X POST http://localhost:13305/api/v1/pull \
     -H "Content-Type: application/json" --data-binary @router.json

# 3. Route a request and inspect the decision (-i prints response headers)
#    (metadata rules: add "metadata": {"<key>": "<string>"} to the body)
curl -i -X POST http://localhost:13305/api/v1/chat/completions \
     -H "Content-Type: application/json" \
     -d '{"model": "<model_name>", "route_trace": true,
          "messages": [{"role": "user", "content": "<test prompt>"}]}'
```

The `x-lemonade-route` response header carries the matched rule id (or
`default`). With `"route_trace": true` the body also carries
`x_lemonade_route`: `{ route_to, matched_rule, default_used, outputs,
trace[] }`.

## Step 9 - Print instructions for the user to verify routing themselves

**Mandatory.** A registered policy can still misroute everything with HTTP
200 and no error. Never call the server yourself - print the commands.

Print **two** test curl commands (adapt Step 8b's command #3 for both), one
phrased to clearly hit a specific rule (or Mode A intent), one phrased to hit
nothing so it should land on `default_model`. Then print these reading
instructions immediately after:

- Read `x_lemonade_route`, not the HTTP status. **`default_used: true`** (with
  `matched_rule: ""`) is the fallback signal - not an empty `rationale`.
- Classifier rules: a `trace[]` `score` stuck at `0.0` on a clear hit means
  the `labels` don't match the model's outputs. `error` in the entry = the
  condition failed (`on_error` decided); `truncated: true` = the model read
  only part of the prompt.
- **`cost_select` / `cost`**: `default_used: true` on every request means no
  candidate is priced - fix the model registrations, not the policy.
- If either check fails, the fix is a more capable `router.model` for Mode A
  misroutes, or a corrected `labels` entry for classifier mismatches - tell
  the user to report the result back so you can revise and re-validate.

## Defaults summary

| Field | Default when the user doesn't say |
|-------|-----------------------------------|
| `model_name` | `user.<default-candidate-slug>-Router` (never reuse a name already used earlier in this conversation) |
| `default_model` | the "small/local/safe" candidate, else first mentioned |
| mode | rules if any concrete signal is named; `cost_select` if price is the only criterion; else LLM-as-router |
| classifier `id` / rule `id` | `clf-N` / `rule-N` |
| `on_error` | `match_false` |
| `default_label` | first label / concept / option (`systemone`) |
| classifier type | `zero_shot` / `systemone` over `llm` for plain topic or yes/no signals when no chat judge is named (Step 5) |
| `on_truncation` | omit (= `score`); `fail` + `on_error: match_true` for a local privacy rule |
| `min_score` | `0.5` |
| `outputs` | omit |
| router prompt | intent only - no reply-format instruction (Step 4) |
| `router.model` (Mode A) | most capable candidate, not the cheapest (Step 4) |

Worked NL → JSON pairs live in `examples.md`; the full schema, parser error
matrix, and model-capability table live in `reference.md`; the offline
validator is `scripts/validate.py` (run it - see Step 8).

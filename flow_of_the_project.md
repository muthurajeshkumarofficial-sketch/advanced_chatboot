# Groker

An advanced conversational AI assistant with persistent memory, selective retrieval-augmented generation, and dynamic tool use — built from scratch as a production-style reference implementation (not a LangChain quickstart wrapper).

---

## 1. What Groker Is

Groker is a ChatGPT-style chatbot that:

- Holds a real conversation across sessions, remembering recent context automatically.
- Recalls older, unrelated conversations *only* when the current question actually needs that history (not on every turn).
- Decides for itself when it needs external help — the current time, a web search, or the contents of an uploaded PDF — and calls the right tool instead of guessing or hallucinating.
- Is built as separate, inspectable pieces (graph nodes, tools, storage, retrieval) rather than one big prompt, so each part can be tested, logged, and improved independently.

The goal of the project is not "wire up an LLM API" — it's to demonstrate real engineering judgment: state management across turns, retrieval relevance (not just retrieval existence), and tool orchestration that mimics how production assistants actually behave.

---

## 2. Core Feature Set

### 2.1 Conversation & Memory
| Feature | Description |
|---|---|
| Multi-turn chat | Standard conversational loop with full turn history |
| Session persistence | Conversations survive server restarts (MongoDB-backed) |
| Short-term memory | Last N turns of the *current* session, always injected into context |
| Long-term memory (RAG) | Older sessions embedded and searchable; retrieved *only* when the router decides the query needs user-specific history |
| Session titling | Auto-generated short title per session (like ChatGPT's sidebar) |

### 2.2 Tool Use

**MVP tools**

| Tool | Purpose | Trigger |
|---|---|---|
| `get_current_datetime` | Returns current date/time (and timezone) | Time-related or greeting-relevant queries — LLM decides "good morning" vs "good evening" itself from the returned time, the tool doesn't hardcode a greeting |
| `web_search` | Fetches current external information (news, facts, prices) | Any query needing information outside the model's knowledge or session history |
| `pdf_to_text` | Extracts and structures content from an uploaded PDF (converted to Markdown for clean LLM ingestion) | User uploads a PDF and asks a question about it |
| `calculator` | Sandboxed arithmetic/logic evaluation | Any math the model shouldn't be trusted to do in its head |
| `remember_this` / `recall_about_user` | Explicit user-directed memory write/read, separate from passive RAG | User says "remember that..." or asks "what do you know about me" |

**Additional real-time tools (post-MVP)**

| Tool | Purpose | Trigger |
|---|---|---|
| `url_fetch` | Fetches and summarizes a specific URL the user pastes | User shares a link |
| `weather_lookup` | Current weather for a location | Weather-related queries |
| `currency_unit_convert` | Currency/unit conversion via live rates | Conversion queries |
| `news_search` | Targeted current-events search (distinct from general web search, tuned for recency) | "What happened today in X" style queries |
| `code_execution` (sandboxed) | Runs small snippets for data manipulation or verification | Data/logic-heavy questions beyond a calculator's scope |
| `image_understanding` | Describes/analyzes an uploaded image | User uploads an image instead of a PDF |

### 2.3 Supporting Systems (beyond tools)

These aren't "tools" the LLM calls — they're infrastructure that makes the assistant behave reliably in real time:

| System | Purpose |
|---|---|
| **Streaming (SSE)** | Token-by-token response delivery instead of blocking until the full answer is ready |
| **Rate limiting / usage tracking** | Per-user request caps and token/cost tracking — necessary once a paid LLM API is in the loop |
| **Tool-call logging** | Every tool invocation recorded (args, result, latency) — foundation for debugging and the eval harness |
| **Input moderation/guardrail node** | Cheap classification pass before generation to reject unsafe/off-topic input |
| **Caching layer** | Cache repeated tool calls (e.g., same web search within a short window) to cut latency and API cost |
| **Background summarization job** | Periodically compresses old session turns into summaries before embedding, so FAISS memory stays compact and relevant instead of growing unbounded |
| **Health/readiness checks** | Standard for any deployed service — confirms Mongo, FAISS index, and Gemini connectivity before serving traffic |
| **Observability/tracing** | LangSmith or a custom trace view showing router decision → tool call(s) → memory fetch → generation, per turn |

### 2.3 Routing Intelligence
A lightweight classification step runs before generation on every turn, deciding:
- Does this need a tool? Which one?
- Does this need long-term memory retrieval?
- Or is this answerable directly from short-term context?

This routing step is the actual "brain" of the assistant — it's what makes tool/memory use *selective* rather than "always run everything and hope."

---

## 3. Tech Stack

| Layer | Choice | Why |
|---|---|---|
| LLM | Gemini API | Primary generation + routing/classification calls |
| Orchestration | LangGraph | Explicit state graph — conditional edges for routing, tool calls, and memory retrieval |
| Tool binding | LangChain | `@tool` decorators + `bind_tools` for native function calling |
| Session storage | MongoDB | Source of truth: sessions, messages, users, tool-call logs |
| Vector store | FAISS | Embedding index for long-term memory retrieval, built and managed manually |
| PDF parsing | `pymupdf4llm` | PDF → Markdown extraction |
| Backend | FastAPI | REST + streaming endpoints |
| Deployment | Docker + GitLab CI/CD | Containerized, reproducible builds |

---

## 4. Architecture

```
                        ┌─────────────────────────┐
                        │        FastAPI           │
                        │   (chat endpoint, SSE)    │
                        └────────────┬─────────────┘
                                     │
                        ┌────────────▼─────────────┐
                        │     LangGraph Orchestrator │
                        └────────────┬─────────────┘
                                     │
                ┌────────────────────┼─────────────────────┐
                │                    │                      │
        ┌───────▼───────┐   ┌────────▼────────┐   ┌─────────▼────────┐
        │  Router Node    │   │  Short-term Mem  │   │   Long-term Mem   │
        │ (classifies      │   │ (recent turns,    │   │ (FAISS retrieval, │
        │  intent, decides  │   │  always injected)  │   │  conditional only) │
        │  tool/RAG need)   │   └──────────────────┘   └───────────────────┘
        └───────┬───────┘
                │
     ┌──────────┼───────────┐
     │          │           │
┌────▼────┐ ┌───▼───┐ ┌─────▼─────┐
│ datetime │ │ web    │ │ pdf_to_   │
│  tool    │ │ search │ │  text     │
└────┬────┘ └───┬───┘ └─────┬─────┘
     │          │           │
     └──────────┼───────────┘
                │
        ┌───────▼────────┐
        │  Gemini (final   │
        │  response gen)   │
        └───────┬────────┘
                │
        ┌───────▼────────┐
        │   MongoDB write  │
        │  (persist turn,  │
        │   log tool use)  │
        └─────────────────┘
```

### 4.1 MongoDB Schema (initial)

- `sessions` — session metadata: `session_id`, `user_id`, `title`, `created_at`, `last_active`
- `messages` — turn-level data: `session_id`, `role`, `content`, `timestamp`, `tool_calls`
- `users` — user profile / preferences
- `tool_logs` — every tool invocation: `tool_name`, `args`, `result`, `latency_ms`, `session_id`
- `faiss_id_map` — maps FAISS integer vector IDs → MongoDB message/session `_id`s (FAISS returns raw indices, not Mongo IDs, so this mapping is required infrastructure, not optional)

### 4.2 FAISS Long-Term Memory & RAG Strategy

**Stage 1 (MVP) — Conditional Naive RAG**
1. Router node classifies the turn and sets `needs_memory = true/false`, once, upfront.
2. If true: embed the query → FAISS similarity search → top-k chunks.
3. **Relevance threshold check** — if the top result's similarity score is below a cutoff, discard retrieval entirely rather than injecting weak context. This is what separates working RAG from "always inject whatever came back."
4. Retrieved chunks are injected into the prompt; generation proceeds.

This is intentionally *not* a full ReAct/Agentic RAG loop at this stage — the retrieval decision is made once per turn by the router, not iterated on by the model. That keeps cost and latency predictable while the rest of the system is being built.

**Stage 2 (Advancement) — Agentic RAG via bounded tool-chaining loop**
Memory retrieval becomes one of the tools available inside the bounded ReAct-style loop (see §7, Planned Advancements): the model can retrieve, judge the result insufficient, reformulate the query or fall back to `web_search`, and retry — capped at 2–3 iterations to prevent runaway cost/looping. This reuses the same loop infrastructure as general tool-chaining rather than being a separate system.

**Index details**
- FAISS index (flat to start — exact search, no tuning needed; upgrade to IVF/HNSW only once corpus size makes flat search slow).
- Persisted to disk, loaded on startup; new sessions embedded incrementally rather than a full rebuild.
- Old session turns periodically summarized (background job) before embedding, so the index stays compact and relevant rather than growing unbounded with raw turns.

---

## 5. End-to-End Flow (Single Turn, Full System)

This is what happens for one user message, once every planned piece is in place:

```
1.  User sends message (text, optionally + PDF/image attachment)
           │
2.  FastAPI receives request → loads session_id, user_id
           │
3.  Guardrail / moderation node
      - Cheap classification: is this input safe/on-topic?
      - Reject early if not → skip to step 10 with a refusal
           │
4.  Short-term memory always loaded
      - Last N turns for this session pulled from MongoDB `messages`
      - Injected into context unconditionally (no retrieval needed)
           │
5.  Router node (single classification call)
      - needs_tool? which one? (datetime / web_search / pdf_to_text /
        calculator / remember_this / recall_about_user / url_fetch /
        weather / currency / news_search / image_understanding)
      - needs_memory? (long-term FAISS retrieval)
           │
6.  Conditional branch — tools
      - If a tool is flagged: check cache first (e.g., recent identical
        web search) → call tool if not cached → log to `tool_logs`
        (name, args, result, latency)
      - Tool result returned to the graph state
           │
7.  Conditional branch — long-term memory (if flagged)
      - Embed current query
      - FAISS similarity search → top-k chunks
      - Relevance threshold check — discard if below cutoff
      - [Stage 2 only] If result judged insufficient, reformulate
        query or fall back to web_search, retry (max 2–3 iterations)
           │
8.  Generation
      - Gemini call with: short-term memory + tool result(s) +
        retrieved memory (if any) + user message
      - Response streamed back to client (SSE), token by token
           │
9.  Persist turn
      - Write user message + assistant response to MongoDB `messages`
      - Update `sessions.last_active`
      - First turn only: fire a cheap call to auto-generate session title
           │
10. Background jobs (async, not blocking the response)
      - Periodic summarization of aging session turns
      - Re-embedding of summarized content into FAISS
      - Usage/rate-limit counters updated
           │
11. Response fully delivered to user
```

### Notes on why this ordering matters
- **Guardrail before everything else** — cheapest possible rejection point, avoids wasting a tool call or Gemini generation on input that shouldn't be answered.
- **Short-term memory is unconditional, long-term memory is conditional** — this is the core design principle from day one: recent context is cheap and always useful; old-session retrieval is comparatively expensive and only worth it when the router says so.
- **Caching sits in front of tools, not behind them** — a repeated web search or weather lookup within a short window shouldn't re-hit an external API.
- **Persistence and background jobs happen after the response is already streaming** — the user shouldn't wait on logging or summarization.

---

## 6. Build Order

1. LangGraph skeleton — single node, Gemini round-trip, no tools/memory
2. MongoDB read/write — plain session persistence
3. First tool (`get_current_datetime`) — confirm tool-calling wiring end to end
4. Router node — conditional edges for tool vs. no-tool vs. memory
5. `web_search` tool
6. `pdf_to_text` tool
7. FAISS long-term memory layer (chunking, embedding, incremental indexing, retrieval threshold tuning)
8. Streaming responses (SSE)
9. Tool-call logging + basic observability
10. Evaluation harness (retrieval precision/recall on a small hand-built QA set)

---

## 7. Planned Advancements (post-MVP)

- Message branching (`parent_id` on messages) for edit/regenerate without losing history
- Per-user rate limiting and usage tracking
- Hybrid retrieval (keyword + vector) for short factual queries
- Input moderation/guardrail node before generation
- Multi-step agentic tool chaining (tool result feeds into a decision to call another tool)
- LangSmith or custom trace dashboard for full request visibility

---

## 8. Explicitly Out of Scope (for MVP)

- Multi-modal image generation
- Multi-user real-time collaboration in a single session
- Fine-tuning or custom model training
- Third-party plugin/marketplace ecosystem

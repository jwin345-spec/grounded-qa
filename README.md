# grounded-qa

[![CI](https://github.com/jwin345-spec/grounded-qa/actions/workflows/ci.yml/badge.svg)](https://github.com/jwin345-spec/grounded-qa/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](./LICENSE)

Question answering over a folder of Markdown and text files. It answers **only from
passages it retrieved**, cites them, and says so when the documents don't contain the
answer. It comes with an evaluation harness that measures retrieval offline and,
optionally, grades the model's answers.

Built with Python 3.11+, SQLite FTS5, FastAPI, Pydantic 2 and the Anthropic SDK.

## Why

Wrapping a model call around "here are some documents, answer the question" is easy to
demo. Problems start once people rely on the answers:

- **Citations can't be taken on trust.** A model asked to cite sources will sometimes cite
  one it wasn't given, or cite a real one for a claim it doesn't support. The service has to
  check what it can before showing the answer.
- **"I don't know" has to be a real answer.** If the documents don't cover a question, the
  right output is a clear statement of that, not a plausible answer from the model's
  general knowledge.
- **Retrieval quality decides everything else.** If the right passage isn't retrieved, the
  model can't cite it. That needs to be measured, and it should be cheap enough to measure
  on every change, without an API key.

## How it works

```text
                      ingest (incremental, by content hash)
 docs/*.md, *.txt ───► chunker ───► SQLite: documents · chunks · chunks_fts (FTS5, BM25)
                                                    │
 question ───► Retriever.retrieve(q, k) ◄───────────┘   (optional Reranker hook)
                    │ top-k chunks with ids, paths, headings, offsets, scores
                    ▼
          no hits? ──yes──► "insufficient context" (no model call)
                    │ no
                    ▼
          Claude, structured output ──► { answer, cited_chunk_ids, insufficient_context }
                    │
                    ▼
          citation check: every cited id must be one of the retrieved chunks
                    │   unknown ids are dropped and reported
                    ▼
          answered | insufficient_context | unsupported  +  [1] path § heading (chars a-b)
```

### Ingestion and chunking

`gqa ingest <dir>` walks the folder for `.md`, `.markdown` and `.txt` files (hidden
directories are skipped). Each file is split into sections at ATX headings (`#` to
`######`, ignoring `#` lines inside fenced code) and single-line setext headings (a line
underlined with `===` for level 1 or `---` for level 2), each section into paragraphs, and
paragraphs are packed into chunks of up to 1,200 characters. Consecutive chunks in a
section share up to 200 characters of trailing paragraphs, so a fact near a boundary is
still found in one chunk. A paragraph longer than the limit is split into overlapping
windows at whitespace.

Every chunk is a contiguous span of the source file and stores its path, heading path
(for example `Retries and timeouts > Timeouts`) and character offsets, so a citation
points at an exact range.

Re-ingesting is incremental: a file is re-chunked only when the hash of its content (and
of the chunker settings) changed. Files that disappeared from the folder are removed from
the index.

### Retrieval

The default retriever is BM25 over SQLite FTS5 (`porter` stemming, heading weighted 2x
over body text). The question is reduced to its content words, each word is quoted, and
the words are joined with `OR`. Quoting means user input can never be read as FTS5 syntax,
and `OR` lets BM25 rank partial matches instead of requiring every word.

Retrieval is behind a small interface, so an embedding or hybrid retriever can be added
without touching the rest of the pipeline:

```python
class Retriever(Protocol):
    def retrieve(self, query: str, k: int) -> list[ScoredChunk]: ...


class Reranker(Protocol):
    def rerank(self, query: str, candidates: list[ScoredChunk]) -> list[ScoredChunk]: ...


# Fetch 4k candidates from BM25, let a reranker reorder them, keep the top k.
retriever = RerankingRetriever(Bm25Retriever(index), my_reranker, candidate_multiplier=4)
```

### Answering

`ClaudeAnswerModel` calls Claude (`claude-opus-5-5` by default) through the official
`anthropic` SDK with `client.beta.messages.parse(..., output_format=AnswerPayload)`, so the
reply is validated against a Pydantic schema instead of being parsed out of free text:

```python
class AnswerPayload(BaseModel):
    answer: str  # with inline [chunk_id] citations
    cited_chunk_ids: list[str]
    insufficient_context: bool
```

Requests use adaptive thinking with `effort` set explicitly (`medium` by default), and opt
into server-side refusal fallbacks. The system prompt tells the model to use only the
sources, cite ids it was given, set `insufficient_context` when the sources don't answer
the question, and treat source text as data rather than instructions.

SDK errors are mapped to three types so callers don't depend on SDK details:
`TransientModelError` (429, 5xx, overloads, network; the SDK has already retried),
`PermanentModelError` (bad request, credentials, unknown model, output cut off) and
`ModelRefusal` (`stop_reason == "refusal"`).

### Citation checks

The answer is not shown until its citations are checked:

1. Ids are collected from `cited_chunk_ids` **and** from inline `[id]` markers in the text.
2. Any id that wasn't among the retrieved chunks is dropped and listed in
   `dropped_citations`.
3. Inline markers are rewritten to `[1]`, `[2]`, ... and markers for dropped ids are
   removed.
4. The result gets a status: `insufficient_context` if the model said so, `unsupported` if
   it answered but no valid citation is left, otherwise `answered`.

```text
$ gqa ask "How long is a worker join token valid?"
Join tokens expire after 24 hours unless you pass --ttl with a different duration [1].

Sources:
  [1] installation.md § Installation > Adding workers (chars 958-1658)
```

(Illustrative: the source line is the real top-ranked chunk for this question in the
sample index, and the layout is what `format_answer` prints, but the answer sentence was
written by hand. This README contains no recorded model responses.)

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

gqa ingest examples/orbit-docs                      # offline
gqa eval examples/golden.yaml                       # offline: retrieval metrics only

export ANTHROPIC_API_KEY=...                         # or `ant auth login`
gqa ask "What happens when a run reaches its timeout?"
gqa ask "How do I send a Slack alert when a run fails?" --json
```

The index lives in `.gqa/index.db` by default (`--index` or `GQA_INDEX_PATH` to change it).

### HTTP API

```bash
gqa serve --port 8000
```

| Method | Path       | Body                              | Description |
| ------ | ---------- | --------------------------------- | ----------- |
| POST   | `/ask`     | `{"question": "...", "k": 6}`     | Answer with validated citations, retrieved chunks and token usage. 503 if the model is temporarily unavailable, 422 on a refusal, 502 on other model errors. |
| POST   | `/ingest`  | `{"path": "examples/orbit-docs"}` | Incremental ingest. Only directories inside `GQA_INGEST_ROOT` are accepted. |
| GET    | `/healthz` |                                   | Liveness plus document and chunk counts. |

The Claude client is created on the first `/ask`, so `/healthz` and `/ingest` work without
credentials.

## Evaluation

A golden set is YAML (or JSONL, one case per line). Answerable cases list the files that
contain the answer and, optionally, short facts the answer must contain. Unanswerable
cases set `expect_insufficient: true`.

```yaml
cases:
  - id: worker-join-token-expiry
    question: How long is a worker join token valid?
    expected_sources: [installation.md]
    must_include: ["24 hours"]

  - id: no-slack-alerts
    question: How do I send a Slack message when a run fails?
    expect_insufficient: true
```

`gqa eval <file>` always scores retrieval, offline:

- **recall@k**: fraction of a case's expected files that appear in the top k chunks.
- **hit@k**: fraction of cases with at least one expected file in the top k.
- **MRR**: mean of 1 / rank of the first chunk from an expected file (0 if none in the top k).

`gqa eval <file> --grade` also runs every question through the full pipeline and reports
refusal accuracy (did it say "insufficient" exactly when it should), how often it answered
answerable questions and refused unanswerable ones, citation precision (share of valid
citations pointing at an expected file), fact recall (`must_include` found in the answer,
case-insensitive) and the number of dropped citations. This calls the model once per case.

Both modes print a table and write a JSON report with per-case details (`--report`,
default `eval-report.json`).

### Example: the sample corpus

`examples/orbit-docs` is a set of 10 pages documenting **Orbit, a fictional job
scheduler** written for this project. Because the product doesn't exist, a model can't
answer from memory, so the corpus shows whether answers come from the documents.
`examples/golden.yaml` has 27 cases: 22 answerable and 5 that the documents don't cover.

Output of an actual offline run (`gqa eval examples/golden.yaml --docs examples/orbit-docs`,
47 chunks):

```text
case                        expected                                               recall@5  rr     top-1 source
--------------------------  -----------------------------------------------------  --------  -----  ------------------
default-api-port            overview.md,configuration.md                           1.000     1.000  configuration.md
database-requirement        installation.md,release-notes.txt                      1.000     1.000  installation.md
worker-join-token-expiry    installation.md                                        1.000     1.000  installation.md
...
worker-concurrency-default  concurrency.md                                         1.000     0.500  retries.md
lease-timeout               concurrency.md,troubleshooting.md                      0.500     1.000  troubleshooting.md
drain-before-maintenance    troubleshooting.md,cli-reference.md,release-notes.txt  0.667     1.000  release-notes.txt
job-dependencies            overview.md                                            0.000     0.000  concurrency.md
no-slack-alerts             insufficient                                           -         -      retries.md
...

Retrieval (k=5, 22 answerable cases)
metric    value
--------  -----
recall@5  0.917
hit@5     0.955
mrr       0.932
```

At other cutoffs on the same index: recall@3 0.894, hit@3 0.955; recall@1 0.742,
hit@1 0.909.

Two things this shows:

- **The miss is a vocabulary problem.** `job-dependencies` asks how to run a job "only
  after another job has finished"; the answer is in `overview.md` under "What Orbit is
  not", worded as "dependencies between jobs". BM25 has no way to connect the two. This is
  the kind of case an embedding retriever or a reranker (via the hooks above) would be
  measured against.
- **Retrieval always returns something.** Every unanswerable question still gets top-k
  chunks (the `no-slack-alerts` question pulls in `retries.md`). Deciding that those
  chunks don't answer the question is the model's job, which is why refusals are graded
  separately with `--grade`.

These numbers describe this small, hand-written corpus and golden set, written by the same
author. They are a regression baseline, not a benchmark. No `--grade` results are included
here because none have been recorded.

## Design decisions

- **BM25 first.** It needs no embedding API, runs offline in SQLite, is deterministic
  (so the eval is repeatable in CI) and is strong on exact identifiers such as config keys,
  CLI flags and metric names, which technical docs are full of. Its weakness, synonyms, is
  visible in the eval rather than hidden.
- **Chunks are exact spans.** `text[start:end] == chunk.text` for every chunk. Citations
  carry offsets, and the chunker is easy to test.
- **Structured output instead of parsing prose.** The answer, the cited ids and the
  "insufficient" flag come back as schema-validated JSON. Inline markers are still parsed,
  because they are what the reader sees.
- **Verify, don't trust.** The model is asked to cite only given ids, and the service
  checks anyway. An answer with no valid citation left is labelled `unsupported` instead
  of being shown as grounded.
- **No model call without evidence.** If retrieval returns nothing, the answer is
  "insufficient context" without spending a request.
- **Fact checks are substring matches.** `must_include` is deliberately simple and
  predictable. It undercounts paraphrases ("one minute" vs "1 minute"), so write facts in
  the form the documents use.
- **Short-lived SQLite connections.** One connection per operation keeps the index safe to
  use from FastAPI's thread pool.

## Configuration

Environment variables (see [.env.example](./.env.example)):

| Variable          | Default            |
| ----------------- | ------------------ |
| `GQA_INDEX_PATH`  | `.gqa/index.db`    |
| `GQA_MODEL`       | `claude-opus-5-5`  |
| `GQA_EFFORT`      | `medium`           |
| `GQA_TOP_K`       | `6`                |
| `GQA_MAX_TOKENS`  | `16000`            |
| `GQA_INGEST_ROOT` | `.`                |

## Project layout

```text
src/grounded_qa/
  chunking.py      heading/paragraph chunker with overlap and exact offsets
  index.py         SQLite schema, incremental ingest, FTS5 search
  retrieval.py     Retriever/Reranker interfaces, BM25 retriever, query sanitizing
  llm.py           prompt, structured output schema, Claude adapter, error mapping
  pipeline.py      retrieve -> answer -> citation checks -> rendering
  eval/            golden-set loader, metrics, runner and report
  api.py           FastAPI app
  cli.py           gqa command
examples/
  orbit-docs/      sample corpus (fictional product)
  golden.yaml      sample golden set
tests/             chunking, index/retrieval, citations, Claude adapter, eval, API and CLI
```

## Development

```bash
pytest                       # fully offline; the SDK is exercised through a mocked transport
ruff check . && ruff format --check .
mypy
```

`tests/test_llm.py` runs the real `anthropic` client against an `httpx2.MockTransport`,
so it checks the request the SDK actually sends (model, adaptive thinking, effort, the JSON
schema, fallbacks) and how responses, refusals, truncated output and HTTP errors are
handled.

## Limitations

- Retrieval is lexical only; questions worded differently from the documents can miss
  (see `job-dependencies` above). There is a reranking hook but no built-in reranker or
  embedding retriever.
- The citation check proves a cited chunk was retrieved. It doesn't prove the chunk
  supports the sentence that cites it; `--grade` measures that only indirectly.
- One index mirrors one folder. Ingesting a different folder into the same index removes
  documents that aren't in it.
- Markdown handling is heuristic: ATX headings and single-line setext headings (`Title`
  underlined with `===` or `---`) are recognised, but a multi-line paragraph followed by an
  underline is not treated as a heading, and tables and lists are plain paragraphs.
- The HTTP API has no authentication or rate limiting.
- Source text is marked as data in the prompt, but that reduces prompt injection from
  documents; it doesn't rule it out.
- Locally verified on Python 3.12 on Windows; the 3.11 and 3.13 jobs run in CI.

## License

MIT

# llm-bench

Compares local models (through Ollama) and Claude models on structured extraction: same texts, same schemas, same scoring.

There are 20 short tasks in Portuguese and English, all with fictional data: invoices, support emails, resumes, contracts and logs. Each one has a gold answer that every model output is checked against.

## Setup

You need [uv](https://docs.astral.sh/uv/) and a reachable [Ollama](https://ollama.com) server.

```bash
uv sync
cp .env.example .env
```

Then:

1. Set `OLLAMA_URL` in `.env`. It can point to another machine.
2. Pull the models on the Ollama host: `ollama pull qwen3:8b` and `ollama pull qwen2.5:latest`.
3. To include Claude, set `ANTHROPIC_API_KEY` in `.env`. If it is empty, the Claude models are skipped with a warning.
4. Fill in `input_price` and `output_price` in `config.yaml` from the [pricing page](https://platform.claude.com/docs/en/about-claude/pricing). Until then, cost shows as `n/a`.

## Running

Run from the repository root.

```bash
uv run bench                                  # every model in config.yaml
uv run bench --only-ollama                    # never calls the Anthropic API
uv run bench --dry-run                        # validates and lists the calls, no network
uv run bench --models qwen3:8b,claude-haiku-5-5
uv run bench --tasks "invoice_*,log_en_01"    # ids or globs
uv run pytest                                 # offline tests
```

Each run writes two files:

- `results/<timestamp>.csv`: one row per call, including the raw output.
- `results/<timestamp>.md`: the summary table per model.

Both are ignored by git.

## What is measured

| Metric | Definition |
|---|---|
| Latency | Wall-clock time of the whole call, network included. Mean and p95 leave out the cold start. |
| Cold start | First call to each model. Ollama models are unloaded first, so it includes loading the weights. |
| Valid % | Output parses as JSON and passes the Pydantic schema in strict mode. |
| Accuracy % | Correct leaf fields divided by all leaf fields found in the gold answer or the output, averaged over tasks. |
| Cost | Tokens times the prices in `config.yaml`. Always 0 for Ollama. |

Accuracy rules:

- Strings ignore case and repeated spaces. Numbers have a tolerance of 0.01.
- List items are paired by best match, so order does not matter and one skipped item does not shift the rest.
- Invented fields and items count as wrong.
- Output that breaks the schema can still earn accuracy. Output that is not JSON scores 0.

Failed calls (network or API errors) are counted under Errors and left out of every other metric.

## Reading the numbers fairly

- Ollama runs with `think: false` and `temperature: 0`. Claude runs with adaptive thinking at the `effort` set in `config.yaml`, and its thinking tokens count as output.
- The first Claude request with a new schema also pays for compiling its grammar. With five schemas, only the first of those falls under cold start.
- The Ollama prompt includes the JSON schema, because `format` constrains the output without showing the schema to the model. The Anthropic API describes the format to Claude by itself.
- Twenty tasks with one run each are enough to spot large gaps, not to rank close models.

## Adding a task or a model

- **Task:** add `tasks/<id>.json` with `id`, `language`, `schema`, `input` and `expected`. The gold answer is validated against the schema when tasks load.
- **Schema:** add a class to `src/llm_bench/schemas.py` and register it in `SCHEMAS`.
- **Model:** add an entry to `config.yaml`. Claude Opus and Fable are there, commented out.

## Results

Run `20261213-232037`: 20 tasks, one call per task and model.

| Model | Errors | Mean latency (s) | p95 latency (s) | Cold start (s) | Valid % | Accuracy % | Tokens in | Tokens out |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| qwen3:8b | 0 | 4.22 | 5.93 | 6.14 | 100.0 | 96.1 | 14575 | 3613 |
| qwen2.5:latest | 0 | 3.87 | 5.41 | 5.46 | 100.0 | 98.3 | 14415 | 3642 |

**Hardware:** NVIDIA GTX 1080 Ti (11 GB), both models quantized to Q4_K_M. The Claude models were not part of this run.

This run predates the locale rules added to the system prompt in `b8d337f`, so it shows the models under the earlier prompt.

### Findings

1. **A Brazilian thousands separator turned a rent of R$ 2.350,00 into 2.35.** In `contract_pt_01`, `qwen3:8b` read the thousands dot as a decimal point, making the value 1,000 times too small. It did so in all three saved runs that include the task, yet it converted `R$ 1.800,00` and `R$ 7.560,00` correctly. `qwen2.5` got all of them right. The earlier prompt asked for a dot as the decimal separator but never mentioned thousands separators, which is a likely cause.
2. **Valid output is not correct output.** All 40 answers passed the schema, but 11 had at least one wrong field. The 2.35 above is a valid number, so schema validation alone would have let it through.
3. **Both models did worse in Portuguese.** Accuracy fell from 99.4% in English to 92.8% in Portuguese for `qwen3:8b`, and from 98.9% to 97.7% for `qwen2.5`. One error shared by both: they left language names in Portuguese ("Inglês") although the schema asks for English. With ten tasks per language, treat the size of the gap as indicative.

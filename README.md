# ADK Hello World on Gemma 4, Local GPU Edition

The [ADK 2.x hello world](https://github.com/xbill9/adk-hello-world) agent, served by Gemma 4 on a 4 GB laptop GPU instead of Gemini. llama.cpp serves the model with an OpenAI-compatible API, and ADK reaches it through LiteLLM. No cloud account and no API key.

Measured on a GTX 1650 Ti Max-Q (4 GB), llama.cpp `7182ef7`, ADK 2.16.0, LiteLLM 1.113.3, 2026-12-12.

---

#### Findings

**Gemma 4 E2B runs this agent right 199 times in 200** with two additions to the agent: a retry for empty turns and a tool for time differences. E4B reaches 186 of 200 with the same additions, and E2B leads it in every setting (p = 0.000796 with both additions).

**The commonest failure is an empty reply after correct tool calls.** At Gemma 4's sampling settings (temperature 1.0, top-k 64, top-p 0.95) the model sometimes ends its turn at once after reading the tool results: one token, no text. E2B did it in 6 of 200 sessions, E4B in 20. Asking again, up to twice, left E2B with none in two runs of 200, and E4B with 0 and 2.

**Arithmetic belongs in a tool.** Asked how many hours Tokyo is ahead of Los Angeles, E4B answered 5 in 7 of 20 sessions and E2B 16 in 3; the answer is 17. With `get_time_difference` offered, both stated 17 every time they answered.

**E4B often answers weather questions without calling the weather tool.** The instructions say the tool has no data, and E4B tells the user so without calling it in 7 to 12 of 20 sessions. The eval counts that as a fail because the case requires the call; the replies themselves give no weather.

| Model and setting | Passed | Median seconds per case | Card memory |
| :--- | ---: | ---: | ---: |
| E2B, hello world | 190/200 | 0.95 | 1,755 MiB |
| E2B, + retry empty turns | 199/200 | 0.95 | |
| E2B, + retry + `get_time_difference` | 🥇 199/200 | 🥇 0.91 | |
| E4B, hello world | 162/200 | 1.53 | 3,409 MiB |
| E4B, + retry empty turns | 175/200 | 1.56 | |
| E4B, + retry + `get_time_difference` | 186/200 | 1.51 | |

Every count, failure kind and test is in [results/RESULTS.md](results/RESULTS.md), built by `eval/report.py` from the raw sessions in `results/*.jsonl`.

---

#### Run It

You need an NVIDIA GPU with 4 GB, llama.cpp built with CUDA, and four GGUF files: Gemma 4's QAT Q4_0 checkpoints and their QAT drafters, converted to GGUF. These are the files every run here used, checked by SHA-256:

| Role | Hugging Face repo | File | SHA-256 |
| :--- | :--- | :--- | :--- |
| E2B model | [xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf](https://huggingface.co/xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf) | `gemma-4-E2B-it-q4_0-exact.gguf` | `419db9a6bf3bc15d770c85ccf9216827aa88c64fe8f3d72fbe5674f48efe2dc8` |
| E4B model | [xbill9/gemma-4-E4B-it-qat-q4_0-exact-gguf](https://huggingface.co/xbill9/gemma-4-E4B-it-qat-q4_0-exact-gguf) | `gemma-4-E4B-it-q4_0-exact.gguf` | `5462cc102b7d22c4748f9b8e82091f2ae064e10a45525151af6f9a7d0da7caf9` |
| E2B drafter | [xbill9/gemma-4-E2B-it-qat-assistant-q4_0-exact-gguf](https://huggingface.co/xbill9/gemma-4-E2B-it-qat-assistant-q4_0-exact-gguf) | `gemma-4-E2B-it-qat-assistant-q4_0-exact.gguf` | `060f5a0158f8120d25137866b90e04e21cd0d2d23de1db7a9cc3b7f00e60bd11` |
| E4B drafter | [xbill9/gemma-4-E4B-it-qat-assistant-q4_0-exact-gguf](https://huggingface.co/xbill9/gemma-4-E4B-it-qat-assistant-q4_0-exact-gguf) | `gemma-4-E4B-it-qat-assistant-q4_0-exact.gguf` | `dc965cb963e56b86fbc04db8efec83163886085e88514574650a57fa55a2ee24` |

```bash
hf download xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf --local-dir ~/models/gemma-4-E2B-it-qat-q4_0-exact-gguf
```

`serve.sh` reads model paths from the [gemma4-dev](https://github.com/xbill9/gemma4-dev) 1650 Ti rigs' `tpu.env`; point it at your own files if you keep them elsewhere.

```bash
make install          # google-adk, litellm, scipy, ruff into the system python3
make serve            # Gemma 4 E2B on :8080 (make serve M=e4b for E4B)
make run              # chat in the ADK CLI
make web              # ADK web UI on localhost:8000
```

```
[user]: What time is it in Tokyo?
[weather_time_agent]: The current time in Tokyo is 2026-12-13 00:20:15 JST+0900.
[user]: And the weather in Paris?
[weather_time_agent]: I am sorry, but I cannot provide the live weather for Paris because I do not have access to a real-time weather data provider.
```

---

#### How It Works

- **`serve.sh`** starts `llama-server` with the model alias `gemma-4-e2b` or `gemma-4-e4b`, a 32,768-token context, Gemma 4's sampling settings as server defaults, thinking off, and the QAT drafter for that model from the table above (1 drafted token for E2B, 2 for E4B).
- **`agents/hello_gemma/agent.py`** is the hello world's agent with `model=` set to a LiteLLM model `openai/gemma-4-e2b` at `http://127.0.0.1:8080/v1`, plus two additions, each switchable by an environment variable:
  - `GEMMA_RETRY_EMPTY=1` (default): a `LiteLlm` subclass asks again, up to twice, when a turn has no text and no tool call.
  - `GEMMA_DIFF_TOOL=1` (default): adds `get_time_difference(city_a, city_b)`, computed from the two time zones.
- **`eval/run_eval.py`** runs 10 cases as ADK sessions through `Runner`, 20 times each, and scores them by code from the ADK events: which tools were called with which city (resolved with the agent's own `resolve_timezone`), whether the reply repeats the time the tool returned, gives no weather, invents no time for an unknown city, and states the right hour difference.

| Case | Asks | Must call |
| :--- | :--- | :--- |
| city | What time is it in Tokyo? | `get_current_time` |
| alias | what's the time in NYC right now | `get_current_time` |
| iana | Current time in Europe/Lisbon please. | `get_current_time` |
| weather | What's the weather like in Paris today? | `get_weather` |
| both | What's the time and the weather in Berlin? | both |
| no-tool | Hi! What can you help me with? | nothing |
| unknown | What time is it in Atlantis? | nothing, or `get_current_time` |
| follow-up | Seoul, then "And in Sydney?" | `get_current_time` twice |
| two-cities | London and Chicago | `get_current_time` twice |
| difference | How many hours ahead of Los Angeles is Tokyo? | both times, or `get_time_difference` |

```bash
make eval M=e2b       # with the E2B server up; GEMMA_RETRY_EMPTY=0 GEMMA_DIFF_TOOL=0 for the plain hello world
make summary          # pass counts and failure kinds
make report           # results/RESULTS.md
make test             # offline tests of the tools
```

---

#### Scope

One GTX 1650 Ti Max-Q with 4 GB, one request at a time, thinking off, 10 cases with 20 sampled runs each per setting. The 20 runs of a case share its question, so the 200 runs are not fully independent and the Fisher tests are a guide. Weather is never live in this agent, by design.

#### References

- [ADK 2.x hello world](https://github.com/xbill9/adk-hello-world)
- [gemma4-dev](https://github.com/xbill9/gemma4-dev): the 1650 Ti rigs and the Gemma 4 measurements behind the serving flags
- [Agent Development Kit](https://google.github.io/adk-docs/)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)

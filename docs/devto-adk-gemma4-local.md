---
title: "The ADK Hello World on Gemma 4, From a 4 GB Laptop GPU"
published: false
description: "The ADK 2.x hello world agent on Gemma 4 E2B and E4B, served by llama.cpp on a 4 GB GTX 1650 Ti and scored by code over 200 sessions per setting. E2B answers right 199 times in 200 with two small additions: a retry for empty turns and a tool for time differences."
tags: gemma, adk, llamacpp, llm
cover_image: https://raw.githubusercontent.com/xbill9/adk-hello-world-gemma4-local/main/docs/devto-cover.0a028b5e.jpg
---

Gemma 4 E2B runs the ADK 2.x hello world agent right 199 times in 200 on a 4 GB laptop GPU, in 0.91 seconds per question at the median, with 1,755 MiB of the card in use. It gets there with two small additions to the agent: a retry when the model returns an empty turn, and a tool that computes the hours between two cities. The larger E4B fits the same card at 3,409 MiB and scores 186 of 200 with the same additions.

The hello world is the weather and time agent from the ADK quickstart: two tools, `get_current_time` and `get_weather`, and an instruction. Here the model behind it is Gemma 4 on the laptop's own GPU instead of Gemini. llama.cpp serves the model with an OpenAI-compatible API and ADK reaches it through LiteLLM. No cloud account and no API key.

This article provides a step by step deployment guide for the ADK 2.x hello world agent to a local 4 GB GPU, served by llama.cpp with Gemma 4 E2B and E4B. A 10-case eval, scored by code from ADK's own events, runs every setting 200 times.

https://github.com/xbill9/adk-hello-world-gemma4-local

---

#### The Findings

**E2B answers right 199 times in 200** with a retry for empty turns and a `get_time_difference` tool. E4B reaches 186 of 200 with the same two additions, and E2B scores higher in every setting.

**The commonest failure is an empty reply after correct tool calls.** At Gemma 4's sampling settings the model sometimes ends its turn straight after reading the tool results, with no text. E2B did it in 6 of 200 sessions and E4B in 20. Asking again, up to twice, brought E2B to 0 in both settings that use it, and E4B to 0 and 2.

**Arithmetic belongs in a tool.** Asked how many hours Tokyo is ahead of Los Angeles, E4B called both clocks and then answered 5 in 7 of 20 sessions; the answer is 17. With `get_time_difference` offered, both models stated 17 every time they answered.

**E4B often answers weather questions without calling the weather tool.** The instruction says the tool has no live data, and E4B tells the user so directly in 7 to 12 of 20 sessions. The eval counts that as a fail because the case requires the call; none of those replies gives any weather.

**What to do with it.**

- 🟢 Serve E2B. It scores higher, answers in 0.91 s against 1.51 s, and uses 1,755 MiB of the 4,096 MiB card.
- 🟢 Retry a turn that comes back with no text and no tool call. It is one small subclass of ADK's `LiteLlm`.
- 🟢 Put any arithmetic the agent needs into a tool.
- ⚠️ With E4B, expect weather questions answered from the instruction alone about half the time.

---

#### At This Point You Should Have…

- An NVIDIA GPU with 4 GB, here a GTX 1650 Ti Max-Q, and a CUDA driver
- llama.cpp built with CUDA (`-DGGML_CUDA=ON`)
- `python3` with `google-adk` 2.16.0 or later and `litellm` 1.113.3 or later
- The four GGUF files from Step 2, on Hugging Face
- A clone of [adk-hello-world-gemma4-local](https://github.com/xbill9/adk-hello-world-gemma4-local)

---

#### Step 1 — The Machine

A laptop with a GTX 1650 Ti Max-Q and an i7-10750H. Every version recorded at run time:

```plaintext
$ cat results/host.txt
NVIDIA GeForce GTX 1650 Ti with Max-Q Design, 620.73.04, 4096 MiB
Model name:                              Intel(R) Core(TM) i7-10750H CPU @ 2.60GHz
version: 0.7.0-dev (build 909, commit 7182ef7)
Name: google-adk
Version: 2.16.0
Name: litellm
Version: 1.113.3
Python 3.14.7
```

---

#### Step 2 — The Model Files

Gemma 4's QAT Q4_0 checkpoints and their QAT drafters, converted to GGUF, are on Hugging Face. These are the exact files every run here used:

| Role | Hugging Face repo | SHA-256 |
| :--- | :--- | :--- |
| E2B model | `xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf` | `419db9a6…` |
| E4B model | `xbill9/gemma-4-E4B-it-qat-q4_0-exact-gguf` | `5462cc10…` |
| E2B drafter | `xbill9/gemma-4-E2B-it-qat-assistant-q4_0-exact-gguf` | `060f5a01…` |
| E4B drafter | `xbill9/gemma-4-E4B-it-qat-assistant-q4_0-exact-gguf` | `dc965cb9…` |

```bash
hf download xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf --local-dir ~/models/gemma-4-E2B-it-qat-q4_0-exact-gguf
```

Check the download against the hash Hugging Face publishes:

```plaintext
$ sha256sum gemma-4-E2B-it-q4_0-exact.gguf
419db9a6bf3bc15d770c85ccf9216827aa88c64fe8f3d72fbe5674f48efe2dc8  gemma-4-E2B-it-q4_0-exact.gguf
```

The repository README lists all four full hashes.

---

#### Step 3 — Serving With llama.cpp

`serve.sh` starts `llama-server` on port 8080 with a model alias ADK can name, Gemma 4's sampling settings as server defaults (temperature 1.0, top-k 64, top-p 0.95), thinking off, a 32,768-token context and the drafter for speculative decoding:

```bash
llama-server -m gemma-4-E2B-it-q4_0-exact.gguf --alias gemma-4-e2b \
  --host 127.0.0.1 --port 8080 -ngl 99 -c 32768 -fa 1 --parallel 1 \
  --jinja --reasoning off --temp 1.0 --top-k 64 --top-p 0.95 \
  -md gemma-4-E2B-it-qat-assistant-q4_0-exact.gguf --spec-type draft-mtp -ngld all --spec-draft-n-max 1
```

E4B runs the same command with its own files and `--spec-draft-n-max 2`. `make serve` starts E2B and waits for `/health`; `make serve M=e4b` starts E4B. Card memory with each server up:

```plaintext
card memory with the E4B server up (serve.sh e4b, -c 32768): 3409 MiB
card memory with the E2B server up (serve.sh e2b, -c 32768): 1755 MiB
```

---

#### Step 4 — Pointing ADK at the Server

The agent is the hello world's, with `model=` set to a LiteLLM model. LiteLLM's `openai/` prefix sends the request to any OpenAI-compatible endpoint:

```python
root_agent = Agent(
    name="weather_time_agent",
    model=RetryEmptyLiteLlm(
        model="openai/" + os.environ.get("GEMMA_MODEL", "gemma-4-e2b"),
        api_base=os.environ.get("GEMMA_API", "http://127.0.0.1:8080/v1"),
        api_key="local",  # llama-server checks no key; LiteLLM needs one set
    ),
    description=("Agent to answer questions about the time and weather in a city."),
    instruction=(
        "You are a helpful agent who can answer questions about the current "
        "time in supported cities. The weather tool does not have a live data "
        "provider; clearly tell users when weather data is unavailable."
    ),
    tools=TOOLS,
)
```

`RetryEmptyLiteLlm` and the third tool in `TOOLS` are the two additions, covered in Steps 9 and 10. Each has an environment switch, so the plain hello world is one setting away: `GEMMA_RETRY_EMPTY=0 GEMMA_DIFF_TOOL=0`.

---

#### Step 5 — The Agent in the ADK CLI

With the E2B server up:

```plaintext
$ printf 'What time is it in Tokyo?\nHow many hours ahead of Los Angeles is Tokyo?\nexit\n' | adk run agents/hello_gemma
[weather_time_agent]: The current time in Tokyo is 07:32:56 JST (on December 13, 2026).
[weather_time_agent]: Tokyo is 17 hours ahead of Los Angeles.
```

The laptop's clock read 17:32 EST, so both answers are right.

---

#### Step 6 — The Agent in the ADK Web UI

`make web` serves ADK's developer UI on `localhost:8000`. Three questions typed into it in Chrome, with the events the page listed:

```plaintext
#1 What time is it in Tokyo?
#2 get_current_time("Tokyo")
#4 The current time in Tokyo is 7:30 AM on December 13, 2026.
#5 How many hours ahead of Los Angeles is Tokyo?
#6 get_time_difference
#8 Tokyo is 17 hours ahead of Los Angeles.
#11 What's the weather like in Paris today?
#12 I am sorry, but I do not have access to live weather data. Therefore, I cannot tell you what the weather is like in Paris today.
```

The weather answer came without a `get_weather` call. That is the miss the eval in Step 7 counts, here from E2B in a session that already held two turns.

---

#### Step 7 — The Eval

`eval/run_eval.py` runs ten questions as ADK sessions through ADK's `Runner`, 20 times each, and scores every session by code from the events ADK records: which tools were called and for which city, whether the reply repeats the time the tool returned, gives no weather, invents no time for an unknown city, and states the right hour difference.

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
make eval M=e2b       # 200 sessions into results/e2b.jsonl
make summary          # pass counts and failure kinds
```

The city a tool was called with is resolved through the agent's own `resolve_timezone`, so "NYC", "New York" and "America/New_York" all count as the same city.

---

#### Step 8 — The Hello World As Written

Both models, the agent exactly as the hello world defines it, two tools:

```plaintext
== e2b: 190 of 200 passed, median 0.95 s per case
   failures: empty reply after tool calls 6, no tool call 1, wrong hour difference 3
== e4b: 162 of 200 passed, median 1.53 s per case
   failures: empty reply after tool calls 20, no tool call 8, wrong hour difference 9, tool-call markup in the reply 1
```

The largest group is the empty reply. A session from E4B on the difference case: both tools called with the right cities, both times returned, then a final turn with nothing in it:

```plaintext
"calls": [["get_current_time", "Asia/Tokyo"], ["get_current_time", "America/Los_Angeles"]],
"tool_times": ["00:29", "07:29"],
"final": [""],
"final_events": [{"finish_reason": "FinishReason.STOP", "error_code": "MODEL_RETURNED_NO_CONTENT", "parts": []}]
```

The user sees no answer. The tools did their work.

---

#### Step 9 — Retry Empty Turns

A subclass of ADK's `LiteLlm` collects the model's response and, when it holds no text and no tool call, asks again, up to twice:

```python
class RetryEmptyLiteLlm(LiteLlm):
    async def generate_content_async(self, llm_request, stream=False):
        tries = 3 if os.environ.get("GEMMA_RETRY_EMPTY", "1") == "1" else 1
        for attempt in range(tries):
            responses = [r async for r in super().generate_content_async(llm_request, stream=stream)]
            parts = [p for r in responses if r.content and r.content.parts for p in r.content.parts]
            if any((p.text or "").strip() or p.function_call for p in parts) or attempt == tries - 1:
                for r in responses:
                    yield r
                return
```

The sampling is random, so the same request asked again usually comes back with text:

```plaintext
== e2b-retry: 199 of 200 passed, median 0.95 s per case
   failures: wrong hour difference 1
== e4b-retry: 175 of 200 passed, median 1.56 s per case
   failures: no tool call 12, wrong hour difference 13
```

Empty replies went to 0 for both models. E2B moved from 190 to 199 (Fisher's exact test, p = 0.0107). E4B's remaining failures are the hour difference and the weather case.

---

#### Step 10 — Arithmetic in a Tool

With the retry on, E4B answered the difference question with a number every time, and stated 17 in 7 of 20. Its other answers:

```plaintext
hour differences stated: {'17': 7, '5': 10, '12': 1, '16': 2} (expected 17)
```

One of the sessions that answered 5: the tools returned 07:38 in Los Angeles and 00:38 in Tokyo, and the reply was:

```plaintext
Tokyo is 5 hours ahead of Los Angeles right now.
```

Getting 17 from those two clock times means seeing that Tokyo's 00:38 falls on the next day. `get_time_difference` takes that step out of the model and computes the hours from the two time zones' UTC offsets:

```python
def get_time_difference(city_a: str, city_b: str) -> dict[str, Any]:
    """Returns how many hours city_a's clock is ahead of city_b's right now (negative if behind)."""
    tz_a, tz_b = resolve_timezone(city_a), resolve_timezone(city_b)
    ...
    now = datetime.datetime.now(datetime.timezone.utc)
    hours = (now.astimezone(ZoneInfo(tz_a)).utcoffset()
             - now.astimezone(ZoneInfo(tz_b)).utcoffset()).total_seconds() / 3600
    return {"status": "success", "report": f"{city_a} is {hours} hours ahead of {city_b}", "hours_ahead": hours}
```

With it offered:

```plaintext
== e2b-retry-difftool: 199 of 200 passed, median 0.91 s per case
   hour differences stated: {'17': 20} (expected 17)
== e4b-retry-difftool: 186 of 200 passed, median 1.51 s per case
   hour differences stated: {'17': 19} (expected 17)
```

Every stated difference was 17. The one E4B session missing from the 19 is an empty reply that survived both retries.

---

#### Step 11 — The Weather Case

E4B's remaining failures are almost all on one question:

```plaintext
== e4b-retry-difftool: 186 of 200 passed
   city 20/20  alias 20/20  iana 19/20  weather 9/20  both 19/20  no-tool 20/20  unknown 20/20  follow-up 20/20  two-cities 20/20  difference 19/20
   weather answered without calling the tool: 11, of which no weather given: 11
```

A typical reply:

```plaintext
I'm sorry, but I don't have access to live weather data. I can tell you the current time in Paris if you'd like!
```

The instruction tells the model the weather tool has no live data, and E4B acts on that without calling the tool. The reply is correct for the user. The eval requires the call, because a weather tool with a real provider behind it would have the answer. Counted as passes, those 11 sessions would put E4B at 197 of 200 (arithmetic on the counts above, not a separate run).

---

#### 🔎 Tip: Score the Agent From Its Events

```python
async for ev in runner.run_async(user_id="u", session_id=s.id, new_message=msg):
    for fc in ev.get_function_calls() or []:
        calls.append([fc.name, tz_of(fc.args), fc.args])  # tz_of resolves the city with the agent's resolve_timezone
    for fr in ev.get_function_responses() or []:
        rep_ = (fr.response or {}).get("report", "")
        m = re.search(r"\d{4}-\d{2}-\d{2} (\d{2}):(\d{2})", rep_)
        if m:
            times.append(f"{m.group(1)}:{m.group(2)}")
```

ADK's events record every tool call with its arguments and every tool result. Scoring from them answers "did it call the tool for the right city, and repeat the time the tool gave" exactly, by code, for every one of 1,200 sessions. Reading final replies alone would have counted E4B's weather answers as passes and missed which clock times the wrong differences came from.

---

#### Compare and Contrast

Both models with both additions, 200 sessions each:

| Model | Passed | Median s per case | Card memory |
| :--- | ---: | ---: | ---: |
| 🥇 E2B | 199/200 | 0.91 | 1,755 MiB |
| 🥈 E4B | 186/200 | 1.51 | 3,409 MiB |

All six settings:

| Setting | E2B | E4B |
| :--- | ---: | ---: |
| Hello world | 190/200 | 162/200 |
| + retry empty turns | 199/200 | 175/200 |
| + retry + `get_time_difference` | 199/200 | 186/200 |

- **E2B.** 🟢 Scores higher in every setting (p = 0.000796 with both additions). 🟢 0.91 s per case. 🟢 Half the card's memory. ⚠️ 6 empty replies in 200 without the retry.
- **E4B.** 🟢 Fits a 4 GB card with a 32,768-token context. ❌ 20 empty replies in 200 without the retry. ⚠️ Skips the weather tool in 7 to 12 of 20 sessions.

---

#### So, Which One?

E2B. On this agent it answers right 199 times in 200, in 0.91 seconds at the median, and uses 1,755 MiB of a 4 GB card. E4B fits too and its weather replies are reasonable, but it trails E2B in every setting here and takes 1.51 seconds.

Either way, keep both additions: the retry costs nothing when the model answers, and the time-difference tool turns the hardest question in the set into a lookup.

---

#### Summary

The goal of this article was to run the ADK 2.x hello world agent on Gemma 4 from a 4 GB laptop GPU and measure how often it answers right. The key to the solution was llama.cpp's OpenAI-compatible server behind ADK's LiteLLM model, and an eval that scores every session from ADK's events. The results were:

- 🟢 E2B answers right 199 times in 200 with a retry for empty turns and a `get_time_difference` tool; E4B 186.
- 🟢 The retry removed every empty reply from E2B and all but 2 from E4B.
- ❌ Without the tool, E4B stated the right hour difference in 7 to 9 of 20 sessions and E2B in 17 to 19.
- 🟢 With the tool, every stated difference was right.
- ⚠️ E4B answers weather questions from the instruction without calling the tool in 7 to 12 of 20 sessions.
- 🟢 E2B answers in 0.91 s at the median with 1,755 MiB in use.

Scope: one GTX 1650 Ti Max-Q with 4 GB (driver 620.73.04) and an i7-10750H, llama.cpp `7182ef7`, ADK 2.16.0, LiteLLM 1.113.3, Python 3.14.7, on 2026-12-12. Gemma 4 E2B and E4B QAT Q4_0 GGUFs with their QAT drafters, one request at a time, thinking off, Gemma 4's sampling settings. Ten cases, 20 sampled sessions each per setting; the 20 sessions of a case share its question, so the 200 are not fully independent and the Fisher tests are a guide. The agent runs on the local GPU only; there is no hosted deployment. Weather is never live in this agent, by design.

The strategy for running the ADK hello world on Gemma 4 from a 4 GB local GPU was validated with an incremental step by step approach.

---

#### References

- [adk-hello-world-gemma4-local on GitHub](https://github.com/xbill9/adk-hello-world-gemma4-local)
- [The full results: results/RESULTS.md](https://github.com/xbill9/adk-hello-world-gemma4-local/blob/main/results/RESULTS.md)
- [ADK 2.x hello world](https://github.com/xbill9/adk-hello-world)
- [Agent Development Kit](https://google.github.io/adk-docs/)
- [Exact Q4_0 Gemma 4 E2B GGUF on Hugging Face](https://huggingface.co/xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf)
- [Exact Q4_0 Gemma 4 E4B GGUF on Hugging Face](https://huggingface.co/xbill9/gemma-4-E4B-it-qat-q4_0-exact-gguf)
- [gemma4-dev: the 1650 Ti rigs](https://github.com/xbill9/gemma4-dev)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [LiteLLM](https://github.com/BerriAI/litellm)

Hope you enjoyed it!

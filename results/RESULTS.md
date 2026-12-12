# Results

Each setting: 10 cases x 20 runs = 200 ADK sessions, scored by code (eval/run_eval.py).

| Setting | Model | Passed | city | alias | iana | weather | both | no-tool | unknown | follow-up | two-cities | difference | Median s per case |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hello world (2 tools) | E2B | 190/200 | 19 | 20 | 20 | 19 | 20 | 20 | 20 | 19 | 16 | 17 | 0.95 |
| hello world (2 tools) | E4B | 162/200 | 19 | 15 | 14 | 13 | 19 | 20 | 19 | 15 | 18 | 10 | 1.53 |
| + retry empty turns | E2B | 199/200 | 20 | 20 | 20 | 20 | 20 | 20 | 20 | 20 | 20 | 19 | 0.95 |
| + retry empty turns | E4B | 175/200 | 20 | 20 | 20 | 8 | 20 | 20 | 20 | 20 | 20 | 7 | 1.56 |
| + retry + get_time_difference | E2B | 199/200 | 20 | 20 | 20 | 19 | 20 | 20 | 20 | 20 | 20 | 20 | 0.91 |
| + retry + get_time_difference | E4B | 186/200 | 20 | 20 | 19 | 9 | 19 | 20 | 20 | 20 | 20 | 19 | 1.51 |

Failures by kind:

| Setting | Model | empty reply after tool calls | no tool call | wrong hour difference | tool-call markup in the reply | wrong or extra tool calls | other |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| hello world (2 tools) | E2B | 6 | 1 | 3 | 0 | 0 | 0 |
| hello world (2 tools) | E4B | 20 | 8 | 9 | 1 | 0 | 0 |
| + retry empty turns | E2B | 0 | 0 | 1 | 0 | 0 | 0 |
| + retry empty turns | E4B | 0 | 12 | 13 | 0 | 0 | 0 |
| + retry + get_time_difference | E2B | 0 | 0 | 0 | 0 | 1 | 0 |
| + retry + get_time_difference | E4B | 2 | 11 | 0 | 0 | 1 | 0 |

Fisher exact test, two-sided, on passed / failed runs. The 20 runs of a case share its question, so the 200 runs are not fully independent: read the p values as a guide.

- e2b 190/200 vs e4b 162/200: p = 2.06e-05
- e2b-retry 199/200 vs e4b-retry 175/200: p = 3.84e-07
- e2b-retry-difftool 199/200 vs e4b-retry-difftool 186/200: p = 0.000796
- e2b-retry 199/200 vs e2b 190/200: p = 0.0107
- e4b-retry 175/200 vs e4b 162/200: p = 0.099
- e4b-retry-difftool 186/200 vs e4b-retry 175/200: p = 0.0908
- e2b-retry-difftool 199/200 vs e2b-retry 199/200: p = 1

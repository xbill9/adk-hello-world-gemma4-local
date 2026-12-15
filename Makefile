# ADK hello world on Gemma 4, served on a local GPU by llama.cpp

AGENTS := agents
M ?= e2b

.PHONY: help install serve stop run web eval summary report lint format test

help:
	@echo "make install          pip install the requirements (system python3, no venv)"
	@echo "make serve [M=e4b]    serve Gemma 4 E2B (default) or E4B on :8080 in the background"
	@echo "make stop             stop the llama.cpp server"
	@echo "make run              chat with the agent in the ADK CLI"
	@echo "make web              ADK web UI on localhost:8000"
	@echo "make eval [M=e4b]     run the 10-case eval 20 times into results/\$$M.jsonl"
	@echo "make summary          pass counts and failure kinds for every results/*.jsonl"
	@echo "make report           write results/RESULTS.md"
	@echo "make lint | format | test"

install:
	pip install -r requirements.txt

serve:
	mkdir -p logs
	$$(command -v setsid) nohup ./serve.sh $(M) > logs/server-$(M).log 2>&1 < /dev/null &
	@for i in $$(seq 120); do curl -sf localhost:8080/health >/dev/null && echo "gemma-4-$(M) up on :8080" && exit 0; sleep 1; done; echo "server not up, see logs/server-$(M).log"; exit 1

stop:
	-pkill -x llama-server

run:
	GEMMA_MODEL=gemma-4-$(M) python3 adk_cli.py run $(AGENTS)/hello_gemma

web:
	GEMMA_MODEL=gemma-4-$(M) python3 adk_cli.py web $(AGENTS)

eval:
	mkdir -p results logs
	GEMMA_MODEL=gemma-4-$(M) python3 eval/run_eval.py results/$(M).jsonl 20 | tee logs/eval-$(M).out

summary:
	python3 eval/summary.py

report:
	cd eval && python3 report.py

lint:
	ruff check agents eval tests adk_cli.py
	bash -n serve.sh

format:
	ruff format agents eval tests

test:
	python3 -m unittest discover -s tests -v

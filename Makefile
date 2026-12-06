PY ?= python
IMAGE ?= yubi-bondpricer
export PYTHONPATH := src

.PHONY: run test check bench docker-build docker-run clean

# One command: price every sample, assert the invariants, write out/*.json (a few seconds).
run:
	$(PY) -m bondpricer.demo --out-dir out

test:
	$(PY) -m pytest

check: run test

# Throughput / latency / parity benchmark on THIS machine (~20 s). Writes out/bench.json.
bench:
	$(PY) -m bondpricer.bench --json out/bench.json

docker-build:
	docker build -t $(IMAGE) .

# One command from a clean machine: build the image and run the end-to-end demo inside it.
docker-run: docker-build
	docker run --rm $(IMAGE)

clean:
	rm -rf out .pytest_cache .hypothesis


.PHONY: setup fetch run-cpu run-myriad lint

setup:
	python -m venv .venv && . .venv/bin/activate && \
	pip install --upgrade pip && pip install -r requirements.txt

fetch:
	. .venv/bin/activate && bash scripts/fetch_models.sh

run-cpu:
	. .venv/bin/activate && \
	cp -n .env.example .env || true && \
	python -m src.app

run-myriad:
	. .venv/bin/activate && \
	cp -n .env.example .env || true && \
	# override DEVICE at runtime if desired
	DEVICE=MYRIAD python -m src.app

lint:
	. .venv/bin/activate && python - <<'PY'
import sys, py_compile, pathlib
for p in pathlib.Path("src").rglob("*.py"):
    print("checking", p)
    py_compile.compile(str(p), doraise=True)
print("OK")
PY

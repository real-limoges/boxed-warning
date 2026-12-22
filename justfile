serve:
    uv run uvicorn boxed_warning.server:app --reload --port 8000

test:
    uv run pytest -q

evals:
    uv run boxed-warning-evals

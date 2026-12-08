serve:
    uv run uvicorn brand_chatbot.server:app --reload --port 8000

test:
    uv run pytest -q

evals:
    uv run brand-chatbot-evals

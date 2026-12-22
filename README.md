# Krillion Coach

Krillion Coach is a Python and Streamlit app for practicing [krillion.io](https://krillion.io/) trivia. For each prompt, it suggests three answers ranging from **Safe** to **Deep Cut** to **Gem**, with an explanation and a caveat for each. I built it as a solo project.

## Run locally

```bash
python -m pip install streamlit python-dotenv openai ollama pydantic
python -m streamlit run app.py
```

| Mode | Setup |
| --- | --- |
| **Demo** | Start here for a preset example. No API key or model download required. |
| **OpenAI** | Set `OPENAI_API_KEY` and `OPENAI_MODEL` in a local `.env` file. Choose a model that supports Structured Outputs. |
| **Ollama** | Start Ollama locally and run `ollama pull qwen3.5:4b`. To use a different model, set `OLLAMA_MODEL` in `.env`. |

## How it works

[`app.py`](app.py) defines a shared Pydantic schema for both providers. OpenAI returns a parsed structured response, while Ollama receives the JSON schema and its output is parsed locally. The Ollama path also checks for blank answers, duplicates, and supported minimum-letter rules, then retries once with feedback if those checks fail.

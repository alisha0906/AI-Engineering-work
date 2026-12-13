# Weather agent

An LLM agent that decides when to call a `get_weather(city)` tool (live data from wttr.in) instead of guessing. Demonstrates prompt-driven tool calling with a regex-parsed function call and a fallback path.

```bash
pip install openai python-dotenv requests
python main.py       # type a city or "weather in Delhi"; "exit" to quit
```
Needs `GOOGLE_API_KEY`.

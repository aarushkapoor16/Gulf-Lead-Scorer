# Gulf Keys Lead Scorer

A prototype that reads a property enquiry (budget, area, move date, message) and scores it
**Hot, Warm or Cold** with a short reason, so the agents at Gulf Keys (Sharjah) know who to call first.
The AI recommends; the agent decides.

Built with **Streamlit** and **Google Gemini** (free tier). All enquiries in this repo are made up.

## Where the AI is

| Part | What it does | AI? |
| --- | --- | --- |
| `scorer/redact.py` | Removes name, contact and nationality; masks names, phones, emails and nationality words in the message | No |
| `scorer/rules.py` | Move-date and budget points (0 to 5) | No |
| `scorer/ai.py` | **Gemini reads the redacted message** and returns readiness points (0 to 5), quoted evidence, missing info, confidence and a reason, as JSON in a fixed schema | **Yes** |
| `scorer/evidence.py` | Drops any AI quote that is not really in the message | No |
| `scorer/combine.py` | Adds the points: 7-10 Hot, 4-6 Warm, 0-3 Cold; errors, low confidence or manipulation go to *Needs agent review* | No |
| `scorer/fairness.py` | Re-scores with a different name and nationality and in polished English; the label should not change | Uses Gemini for the rewrite |

The system prompt is in [`prompts/system_prompt.md`](prompts/system_prompt.md). The app's
**How the AI works** tab shows the prompt, schema, rules and reference prices.

## Run it on your computer

```bash
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # then paste your Gemini key
streamlit run app.py
```

Get a free key at [Google AI Studio](https://aistudio.google.com/apikey).

## Run with Docker

```bash
cp .env.example .env   # then paste your Gemini key
docker compose up --build
```

Or build and run directly:

```bash
docker build -t gulf-keys-lead-scorer .
docker run -p 8501:8501 -e GEMINI_API_KEY="your-key" gulf-keys-lead-scorer
```

Then open [http://localhost:8501](http://localhost:8501).

## Deploy free on Streamlit Community Cloud

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub.
2. **Create app** → this repo → branch → main file `app.py`.
3. **Advanced settings → Secrets**: paste `GEMINI_API_KEY = "..."`.
4. Deploy. The app sleeps after 12 hours without visits, so open it 10 minutes before a demo.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

Unit tests replace Gemini with a fake client, so they need no key. They cover the rule boundaries,
redaction, the evidence check, injection and low-confidence handling, AI failures and the fairness swap.

## Backup mode

If the internet or Gemini fails during a demo, switch on **Backup mode** in the sidebar to replay saved
results. To fill the backup: run the test cases live on the **Test cases** tab, press
**Save these results as backup**, then commit `data/cached_results.json`. Do this locally: Streamlit
Cloud does not keep files written while the app runs.

## Limits

- Prototype only. Gemini's free tier may use prompts to improve Google's products, so never enter real
  client data. Real use needs a paid tier or a provider with a data processing agreement (UAE PDPL).
- Area reference prices in `data/areas.json` are indicative (some published, some estimates). Gulf Keys
  should replace them with its own figures.
- The decision log lives in the browser session; real use needs a database.

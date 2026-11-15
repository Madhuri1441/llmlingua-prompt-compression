# Gemini setup for QAPC

1. Create a Gemini API key in Google AI Studio: https://aistudio.google.com/apikey
2. In the project root, copy `.env.example` to `.env`.
3. Add your key:

   ```env
   GEMINI_API_KEY=your_google_ai_studio_key
   ```

4. Install/update dependencies in the activated project virtual environment:

   ```bat
   pip install -r requirements-dev.txt
   ```

5. Start the app:

   ```bat
   streamlit run app/main.py
   ```

6. In the sidebar, select **LongLLMLingua (paper method)** under Compressor if you want the paper-based compressor, then select **Google Gemini API** under Answerer.
7. Keep the model set to `gemini-3.8-flash` unless your Google AI Studio project shows a different supported model.
8. Run a single small-document comparison first to verify the API setup. The comparison makes three Gemini answer calls (one for each condition); a full benchmark makes many more.

Never share or commit `.env`. It is excluded by `.gitignore`. For API prices and free-tier eligibility, check the current Gemini pricing page: https://ai.google.dev/gemini-api/docs/pricing.


## Free-tier and data note

Google's pricing page lists free-tier access for selected models, subject to model availability and rate limits. It also states that free-tier content may be used to improve Google products; paid-tier content is not used for product improvement under the listed terms. Do not submit confidential or sensitive documents unless their use is approved. Check the current terms and pricing before using the API: https://ai.google.dev/gemini-api/docs/pricing.

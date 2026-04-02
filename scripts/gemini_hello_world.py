#!/usr/bin/env python3
"""Hello World call to Gemini via the Google AI REST API."""

import os, sys
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv

load_dotenv()

import requests


def main():
    api_key = os.environ["GEMINI_API_KEY"]
    model = os.getenv("LLM_MODEL", "gemini-3.1-flash-lite-preview")
    url = (
        f"https://aiplatform.googleapis.com/v1/publishers/google/models/{model}"
        f":generateContent?key={api_key}"
    )

    response = requests.post(
        url,
        headers={"Content-Type": "application/json"},
        json={
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": "Explain how AI works in a few words"}],
                }
            ]
        },
    )

    response.raise_for_status()
    data = response.json()

    text = data["candidates"][0]["content"]["parts"][0]["text"]
    print(text)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Hello World OCR using Gemini — sends a JPG image and extracts text."""

import os, sys, base64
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

    # Look for synthetic images first, fall back to legacy location
    project_root = os.path.dirname(os.path.dirname(__file__))
    image_path = os.path.join(project_root, "synthetic_data", "images", "invoice_00_clean.jpg")
    if not os.path.exists(image_path):
        image_path = os.path.join(project_root, "ocr_sample.jpg")
    with open(image_path, "rb") as f:
        image_b64 = base64.b64encode(f.read()).decode()

    response = requests.post(
        url,
        headers={"Content-Type": "application/json"},
        json={
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "inlineData": {
                                "mimeType": "image/jpeg",
                                "data": image_b64,
                            }
                        },
                        {
                            "text": "Extract all text from this image. Return it as plain text, preserving the layout."
                        },
                    ],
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

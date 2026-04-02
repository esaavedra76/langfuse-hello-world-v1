#!/usr/bin/env python3
"""Hello World call to Amazon Bedrock via the boto3 Converse API."""

import os, sys
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv

load_dotenv()

import boto3


def main():
    region = os.getenv("AWS_REGION", "us-east-1")
    model = os.getenv("LLM_MODEL", "anthropic.claude-sonnet-4-5-20250929-v1:0")

    client = boto3.client("bedrock-runtime", region_name=region)

    response = client.converse(
        modelId=model,
        messages=[
            {
                "role": "user",
                "content": [{"text": "Explain how AI works in a few words"}],
            }
        ],
        inferenceConfig={
            "maxTokens": 256,
            "temperature": 0.7,
        },
    )

    text = response["output"]["message"]["content"][0]["text"]
    print(text)


if __name__ == "__main__":
    main()

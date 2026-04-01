# AWS Bedrock Guide

This guide walks you through enabling Amazon Bedrock model access and connecting it to the Langfuse Hello World demo scripts.

> **Last verified:** March 2026 — AWS Management Console, Bedrock Converse API, Claude and Llama model families.

---

## Prerequisites

- An AWS account ([create one](https://aws.amazon.com/free/))
- AWS CLI installed (optional, for credential setup)
- The Langfuse Hello World project cloned and Docker Compose stack running (`docker compose up -d`)

---

## Step 1 — Enable Bedrock Model Access

Amazon Bedrock requires you to explicitly request access to foundation models before using them.

1. Sign in to the **AWS Management Console** at [console.aws.amazon.com](https://console.aws.amazon.com).
2. In the search bar at the top, search for **Bedrock** and click **Amazon Bedrock**.
3. Make sure you're in a **supported region** (use the region dropdown in the top-right):
   - **US East (N. Virginia)** — `us-east-1` (broadest model support)
   - **US West (Oregon)** — `us-west-2`
   - **Europe (Frankfurt)** — `eu-central-1`
4. In the **left sidebar**, scroll down to **Bedrock configurations** and click **Model access**.
5. Click **Modify model access** (top-right).
6. Select the models you want to use. Recommended for these demos:

| Provider | Model | Model ID |
|----------|-------|----------|
| Anthropic | Claude Sonnet 4.5 | `anthropic.claude-sonnet-4-5-20250929-v1:0` |
| Anthropic | Claude Sonnet 4 | `anthropic.claude-sonnet-4-20250115-v1:0` |
| Anthropic | Claude 3.5 Sonnet v2 | `anthropic.claude-3-5-sonnet-20241022-v2:0` |
| Meta | Llama 4 Scout | `meta.llama4-scout-17b-instruct-v1:0` |

7. For **Anthropic** models, click **Submit use case details**:
   - Fill in the brief form (company name, use case description).
   - Approval is typically **automatic and immediate** (under 1 minute).
8. For **Meta** models, access is granted **automatically** after accepting the EULA.
9. Click **Next**, then **Submit**.
10. Wait for the **Access status** column to show **Access granted** (refresh the page if needed).

---

## Step 2 — Test in the Bedrock Playground

1. In the left sidebar, click **Playgrounds** > **Chat**.
2. In the **Select model** dropdown, choose your model (e.g. Claude Sonnet 4.5).
3. Type a test message and verify you get a response.

---

## Step 3 — Set Up AWS Credentials

The demo scripts use `boto3`, which needs AWS credentials. Choose one method:

### Option A — Environment Variables (simplest)

1. In the AWS Console, go to **IAM** > **Users** > select your user.
2. Click the **Security credentials** tab.
3. Under **Access keys**, click **Create access key**.
4. Select **Application running outside AWS**, click **Next**, then **Create access key**.
5. Copy the **Access key ID** and **Secret access key**.

Add to your `.env`:

```env
AWS_ACCESS_KEY_ID=AKIA...your-key
AWS_SECRET_ACCESS_KEY=your-secret-key
AWS_REGION=us-east-1
```

### Option B — AWS CLI Profile (recommended for development)

```bash
aws configure
# Enter your Access Key ID, Secret Access Key, and region (us-east-1)
```

The `boto3` client automatically reads from `~/.aws/credentials`.

### Option C — IAM Role (for EC2/ECS/Lambda)

If running on AWS infrastructure, attach a role with the `AmazonBedrockFullAccess` managed policy. No credentials needed in `.env`.

### Required IAM Permissions

Your IAM user/role needs at minimum:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": [
        "bedrock:InvokeModel",
        "bedrock:InvokeModelWithResponseStream"
      ],
      "Resource": "arn:aws:bedrock:*::foundation-model/*"
    }
  ]
}
```

Or simply attach the `AmazonBedrockFullAccess` managed policy.

---

## Step 4 — Configure the Project

Edit your `.env` file:

```env
# --- LLM Provider Selection ---
LLM_PROVIDER=aws

# --- AWS Bedrock ---
AWS_REGION=us-east-1
LLM_MODEL=anthropic.claude-sonnet-4-5-20250929-v1:0

# If using env var credentials (Option A):
AWS_ACCESS_KEY_ID=AKIA...
AWS_SECRET_ACCESS_KEY=...
```

---

## Step 5 — Install Dependencies and Run

Install the AWS extra:

```bash
# From the project root
uv sync --extra aws
```

This installs `boto3`, the AWS SDK for Python.

Run the setup script to verify connectivity:

```bash
python scripts/00_setup.py
```

You should see:

```
  Provider: aws | Model: anthropic.claude-sonnet-4-5-20250929-v1:0
  ...
  LLM says: <response from Bedrock>
```

Then run the demos:

```bash
python scripts/01_tracing_basics.py
python scripts/02_prompt_management.py
# ... etc.
```

---

## Available Models

### Anthropic Claude (recommended for these demos)

| Model | Model ID | Context | Notes |
|-------|----------|---------|-------|
| Claude Sonnet 4.5 | `anthropic.claude-sonnet-4-5-20250929-v1:0` | 200K | Latest, best quality |
| Claude Sonnet 4 | `anthropic.claude-sonnet-4-20250115-v1:0` | 200K | Balanced |
| Claude 3.5 Sonnet v2 | `anthropic.claude-3-5-sonnet-20241022-v2:0` | 200K | Proven, lower cost |
| Claude 3.5 Haiku | `anthropic.claude-3-5-haiku-20241022-v1:0` | 200K | Fast, cheapest Claude |

### Meta Llama

| Model | Model ID | Context |
|-------|----------|---------|
| Llama 4 Scout | `meta.llama4-scout-17b-instruct-v1:0` | 128K |

### Amazon Titan

| Model | Model ID | Context |
|-------|----------|---------|
| Titan Text Premier | `amazon.titan-text-premier-v1:0` | 32K |

> Run `aws bedrock list-foundation-models --region us-east-1` to see all available models.

---

## Cost Considerations

Bedrock uses pay-per-token pricing (on-demand). Approximate costs:

| Model | Input (per 1M tokens) | Output (per 1M tokens) |
|-------|-----------------------|------------------------|
| Claude Sonnet 4.5 | $3.00 | $15.00 |
| Claude 3.5 Sonnet v2 | $3.00 | $15.00 |
| Claude 3.5 Haiku | $0.80 | $4.00 |
| Llama 4 Scout 17B | $0.17 | $0.17 |

Running all 8 demo scripts typically uses fewer than 10,000 tokens total, costing well under $0.15.

> See [Amazon Bedrock pricing](https://aws.amazon.com/bedrock/pricing/) for current rates.

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `AccessDeniedException` | Model access not granted — go to Bedrock > Model access and request it |
| `NoCredentialProviders` | AWS credentials not configured — see Step 3 |
| `ValidationException: model not found` | Check model ID spelling; ensure the model is available in your region |
| `ThrottlingException` | Reduce request rate or request a quota increase in Service Quotas |
| `Region not supported` | Switch to `us-east-1` (broadest model support) |
| `ModuleNotFoundError: boto3` | Run `uv sync --extra aws` to install the AWS SDK |

---

## Switching Between Providers

```env
# AWS Bedrock
LLM_PROVIDER=aws

# Back to local Ollama
LLM_PROVIDER=ollama

# Azure OpenAI
LLM_PROVIDER=azure

# Google Gemini
LLM_PROVIDER=gcp
```

No code changes needed — just update `LLM_PROVIDER` and the relevant credentials.

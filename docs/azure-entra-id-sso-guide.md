# Azure Entra ID SSO for Self-Hosted Langfuse

This guide walks you through configuring Azure Entra ID (formerly Azure AD) as the identity provider for your self-hosted Langfuse instance, so you can govern who can access the platform using your organization's directory.

> **Last verified:** March 2026 — Langfuse v3.163.0, Microsoft Entra admin center.

---

## Overview

By default, self-hosted Langfuse uses email/password authentication. You can replace (or supplement) this with Azure Entra ID SSO so that:

- Users sign in with their corporate Microsoft accounts.
- You control access via Entra ID — disable a user there and they lose Langfuse access.
- You can enforce SSO-only login and disable password-based accounts entirely.

All of this works fully self-hosted — no Langfuse Cloud dependency is required.

---

## Licensing & Cost

Langfuse's core is **MIT-licensed** — self-hosting is free with no usage limits. SSO with Azure Entra ID is included in the open-source edition; no Enterprise license is needed.

### Free (open-source)

- All core features: tracing, evals, prompt management, playground, datasets — unlimited.
- SSO via Azure AD / Entra ID, Google, GitHub, and generic OIDC.
- Disabling password authentication, domain-based SSO enforcement.
- Manual RBAC inside Langfuse (Owner, Admin, Member, Viewer).

### Requires Enterprise license

- **SCIM provisioning** — automatic user sync/deprovision from Entra ID.
- **Organization Creators** — admin provisioning API.
- **Instance Management API** — programmatic instance control.
- **UI Customization** — branding and interface modifications.

### Infrastructure cost

Your only cost is the infrastructure you already run: PostgreSQL, ClickHouse, Redis, and S3-compatible storage (MinIO in this project's Docker Compose stack).

> **Tip:** If you later want automatic user provisioning and deprovisioning via SCIM (so that adding/removing users in Entra ID groups automatically reflects in Langfuse), that requires an Enterprise license. Without it, users self-provision on first SSO login and you assign roles manually.

---

## Prerequisites

- A self-hosted Langfuse v3 instance (this project's `docker-compose.yml` stack works).
- An Azure subscription with permissions to create App Registrations in Entra ID.
- Admin access to the Entra ID tenant (or a Global/Application Administrator to help).

---

## Step 1 — Register an Application in Entra ID

1. Sign in to the [Microsoft Entra admin center](https://entra.microsoft.com).
2. Navigate to **Identity** > **Applications** > **App registrations**.
3. Click **+ New registration**.
4. Fill in the fields:
   - **Name**: `Langfuse` (or any descriptive name).
   - **Supported account types**: choose based on your needs:
     - *Single tenant* — only users in your directory.
     - *Multitenant* — users from any Entra ID directory.
   - **Redirect URI**:
     - Platform: **Web** (not "Single-page application").
     - URI: `https://<your-langfuse-domain>/api/auth/callback/azure-ad`
       - For local development: `http://localhost:3000/api/auth/callback/azure-ad`
5. Click **Register**.

> **Important:** The platform must be **Web**, not SPA. Langfuse uses a confidential OAuth2 client flow that requires a server-side redirect.

---

## Step 2 — Create a Client Secret

1. In your new app registration, go to **Certificates & secrets**.
2. Click **+ New client secret**.
3. Add a description (e.g. `langfuse-sso`) and choose an expiry period.
4. Click **Add**.
5. **Copy the `Value` immediately** — this is your `AUTH_AZURE_AD_CLIENT_SECRET`. You will not be able to see it again.

> **Warning:** Copy the secret **Value**, not the **Secret ID**. They are different fields.

---

## Step 3 — Configure the Email Claim

Langfuse identifies users by email. You must ensure the token includes the `email` claim and that every user has an email set in their profile.

1. In your app registration, go to **Token configuration**.
2. Click **+ Add optional claim**.
3. Select **ID** token type.
4. Check **email** and click **Add**.
5. If prompted to add the `email` Microsoft Graph permission, accept it.

### Verify users have email addresses

Every user who will sign in must have the **Email** field populated in their Entra ID profile. Users without an email set will fail to authenticate. Check under **Users** > select a user > **Properties** > **Contact information** > **Email**.

---

## Step 4 — Collect the Required Values

You need three values from the Azure portal. Find them in your app registration's **Overview** page:

| Value | Where to find it |
|-------|-----------------|
| **Application (client) ID** | App registration > Overview |
| **Directory (tenant) ID** | App registration > Overview |
| **Client secret value** | From Step 2 (already copied) |

---

## Step 5 — Configure Langfuse Environment Variables

Add the following environment variables to both the `langfuse-web` and `langfuse-worker` services. In this project's `docker-compose.yml`, add them to the `langfuse-web` environment block:

```yaml
# --- Azure Entra ID SSO ---
AUTH_AZURE_AD_CLIENT_ID: your-application-client-id
AUTH_AZURE_AD_CLIENT_SECRET: your-client-secret-value
AUTH_AZURE_AD_TENANT_ID: your-directory-tenant-id
```

### Full example (added to the langfuse-web service)

```yaml
langfuse-web:
  image: docker.io/langfuse/langfuse:3.163.0
  environment:
    <<: *langfuse-worker-env
    NEXTAUTH_SECRET: mysecretfordev
    NEXTAUTH_URL: https://your-langfuse-domain.com   # must match your actual URL

    # Azure Entra ID SSO
    AUTH_AZURE_AD_CLIENT_ID: xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
    AUTH_AZURE_AD_CLIENT_SECRET: your~secret~value~here
    AUTH_AZURE_AD_TENANT_ID: xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx

    # ... existing LANGFUSE_INIT_* variables ...
```

> **Important:** `NEXTAUTH_URL` must be set to the full URL of your Langfuse instance (e.g. `https://langfuse.example.com`), including the protocol. For local dev, use `http://localhost:3000`.

After adding the variables, restart the stack:

```bash
docker compose down && docker compose up -d
```

The Langfuse login page will now show a **Sign in with Azure AD** button alongside the email/password form.

---

## Step 6 — (Optional) Disable Password Authentication

Once you have confirmed SSO works, you can disable email/password login entirely:

```yaml
AUTH_DISABLE_USERNAME_PASSWORD: "true"
```

This forces all users to authenticate through Entra ID. The email/password form will no longer appear on the login page.

---

## Step 7 — (Optional) Enforce SSO for Specific Domains

To require SSO for users with specific email domains (while allowing password login for others):

```yaml
AUTH_DOMAINS_WITH_SSO_ENFORCEMENT: "example.com,contoso.com"
```

Users whose email matches these domains will be redirected to the SSO flow automatically.

---

## Step 8 — (Optional) Account Linking for Existing Users

If you already have users who signed up with email/password and want them to seamlessly transition to SSO:

```yaml
AUTH_AZURE_AD_ALLOW_ACCOUNT_LINKING: "true"
```

This automatically merges SSO accounts with existing email/password accounts that share the same email address. Enable this during migration, then consider disabling it afterward.

---

## Governing Access

### Controlling who can sign in

In the Entra admin center, you can restrict which users can access Langfuse:

1. Go to **Identity** > **Applications** > **Enterprise applications**.
2. Select the **Langfuse** application.
3. Go to **Properties** and set **Assignment required?** to **Yes**.
4. Go to **Users and groups** and add only the users or groups that should have access.

With assignment required, any user not explicitly assigned will be denied login — even if they are in your tenant.

### Revoking access

Removing a user (or their group) from the Enterprise Application assignment immediately prevents them from starting new sessions. To force-terminate existing sessions, you can also revoke their refresh tokens in Entra ID.

### Role management

Langfuse RBAC roles (Owner, Admin, Member, Viewer) are managed **inside Langfuse**, not mapped from Entra ID groups. After a user first signs in via SSO, an org admin assigns their role within the Langfuse UI. There is currently no automatic group-to-role mapping from Entra ID.

---

## Session Configuration

You can control how long SSO sessions last:

```yaml
AUTH_SESSION_MAX_AGE: 1440   # session duration in minutes (default: 43200 = 30 days)
```

For stricter environments, set this to match your organization's session policy (e.g. `480` for 8 hours).

---

## RBAC & Multitenancy — Protecting Sensitive Traces

When some traces contain sensitive data (PII, financial records, internal prompts, etc.), you need to control **who can see what**. Langfuse provides two isolation mechanisms: **organizations** and **projects**.

### Langfuse's RBAC model

Langfuse has five roles, applicable at both organization and project level:

| Role | Org-level permissions | Project-level permissions |
|------|----------------------|--------------------------|
| **Owner** | Full control: billing, users, projects, settings | Full control of project resources |
| **Admin** | Create projects, manage API keys, invite users | Manage project settings, API keys, members |
| **Member** | Read org members | Create scores, manage datasets, prompts, run evals |
| **Viewer** | None | Read-only access to all project data (traces, scores, prompts) |
| **None** | No access to any project by default | *(used to restrict users to specific projects only)* |

### Strategy 1 — Separate projects by sensitivity (recommended)

Use **one organization** with **multiple projects** to isolate traces by sensitivity level or team:

```
HelloWorld Org
├── project: "production-general"     ← all team members (Member role)
├── project: "production-sensitive"   ← restricted team only (Member role)
└── project: "development"            ← developers (Member role)
```

**How it works:**

1. Create separate projects in the Langfuse UI for each sensitivity tier.
2. Set a user's **org-level role to None** — this removes default access to all projects.
3. Assign **project-level roles** to grant access only to the projects each user needs.
4. In your application code, route traces to the correct project by using different API key pairs:

```python
# Sensitive traces → restricted project
sensitive_langfuse = Langfuse(
    public_key="pk-lf-sensitive-project",
    secret_key="sk-lf-sensitive-project",
)

# General traces → open project
general_langfuse = Langfuse(
    public_key="pk-lf-general-project",
    secret_key="sk-lf-general-project",
)
```

> **Licensing note:** Project-level RBAC (assigning per-project roles with `None` at org level) requires an **Enterprise license** for self-hosted deployments. Without it, all org members see all projects in the organization.

### Strategy 2 — Separate organizations (free, no Enterprise license)

If you need data isolation **without** an Enterprise license, use separate organizations instead:

```
Org: "General Team"
└── project: "production-general"

Org: "Sensitive Data Team"
└── project: "production-sensitive"
```

**How it works:**

1. Create multiple organizations (each user can belong to multiple orgs).
2. Invite only authorized users to the sensitive organization.
3. Each org has its own projects and API keys — complete data isolation.
4. Users switch between organizations via the Langfuse UI.

**Trade-off:** No single unified view across organizations. Users must switch orgs to see different projects, and cross-project analytics (e.g., comparing traces) is not possible across org boundaries.

### Strategy 3 — Separate Langfuse instances (maximum isolation)

For the strictest requirements (regulatory, compliance, air-gapped):

- Deploy **separate Langfuse stacks** (separate databases, separate Docker Compose files).
- Each instance is fully independent — no shared state whatsoever.
- Use Entra ID app registrations per instance to control access at the identity layer.

**Trade-off:** Higher infrastructure cost and operational overhead. Only use this when regulatory requirements mandate physical data separation.

### Combining Entra ID with RBAC

Entra ID controls **who can log in**; Langfuse RBAC controls **what they can see**. Together:

| Layer | Controls | Configured in |
|-------|----------|--------------|
| **Entra ID — App Assignment** | Who can access Langfuse at all | Entra admin center (Enterprise App > Users & Groups) |
| **Entra ID — Groups** | Logical grouping of users (manual assignment basis) | Entra admin center |
| **Langfuse — Org role** | Default access level across all projects | Langfuse UI > Organization > Members |
| **Langfuse — Project role** | Per-project access override (Enterprise) | Langfuse UI > Project > Members |

**Recommended flow for sensitive data:**

1. In **Entra ID**: assign only authorized personnel to the Langfuse Enterprise App.
2. In **Langfuse**: set new SSO users' org role to **None** by default.
3. In **Langfuse**: grant project-level **Member** or **Viewer** roles per user, per project.
4. In your **application code**: route sensitive traces to the restricted project using separate API keys.

> **Note:** There is currently no automatic mapping from Entra ID groups to Langfuse roles. Role assignment in Langfuse is manual (or via the SCIM/Instance Management API with an Enterprise license).

### Summary: what's free vs Enterprise

| Capability | Free (MIT) | Enterprise |
|------------|:----------:|:----------:|
| Org-level RBAC (Owner/Admin/Member/Viewer) | Yes | Yes |
| Multiple organizations for isolation | Yes | Yes |
| Project-level RBAC (None org role + per-project roles) | — | Yes |
| SCIM provisioning (auto-sync users from Entra ID) | — | Yes |
| Instance Management API | — | Yes |

---

## Environment Variables Reference

| Variable | Required | Description |
|----------|----------|-------------|
| `AUTH_AZURE_AD_CLIENT_ID` | Yes | Application (client) ID from the app registration |
| `AUTH_AZURE_AD_CLIENT_SECRET` | Yes | Client secret **value** (not the Secret ID) |
| `AUTH_AZURE_AD_TENANT_ID` | Yes | Directory (tenant) ID |
| `NEXTAUTH_URL` | Yes | Full URL of your Langfuse instance |
| `AUTH_DISABLE_USERNAME_PASSWORD` | No | Set `true` to disable email/password login |
| `AUTH_DOMAINS_WITH_SSO_ENFORCEMENT` | No | Comma-separated email domains forced to use SSO |
| `AUTH_AZURE_AD_ALLOW_ACCOUNT_LINKING` | No | Set `true` to merge SSO and password accounts by email |
| `AUTH_SESSION_MAX_AGE` | No | Session duration in minutes (default: 43200) |

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| No "Sign in with Azure AD" button | Ensure `AUTH_AZURE_AD_CLIENT_ID`, `AUTH_AZURE_AD_CLIENT_SECRET`, and `AUTH_AZURE_AD_TENANT_ID` are all set. All three are required for the button to appear. |
| `AADSTS50011` redirect URI mismatch | The redirect URI in Entra must exactly match `<NEXTAUTH_URL>/api/auth/callback/azure-ad`. Check for trailing slashes and http vs https. |
| Login times out or hangs | Verify the platform is set to **Web** (not SPA) in the app registration redirect URI settings. |
| "Email is required" error | The signing-in user doesn't have an email in their Entra ID profile. Add it under user properties. |
| Used Secret ID instead of Value | `AUTH_AZURE_AD_CLIENT_SECRET` must be the secret **Value** (the long string), not the shorter **Secret ID** GUID. |
| Existing users can't link accounts | Set `AUTH_AZURE_AD_ALLOW_ACCOUNT_LINKING=true` to merge accounts by email. |
| SSO works but password login still shows | Set `AUTH_DISABLE_USERNAME_PASSWORD=true` to hide the password form. |

---

## Further Reading

- [Langfuse Authentication & SSO docs](https://langfuse.com/self-hosting/security/authentication-and-sso)
- [Langfuse RBAC docs](https://langfuse.com/docs/administration/rbac)
- [Langfuse Deployment Strategies (self-hosted)](https://langfuse.com/self-hosting/security/deployment-strategies)
- [Microsoft: Register an application with Entra ID](https://learn.microsoft.com/en-us/entra/identity-platform/quickstart-register-app)
- [Langfuse GitHub Discussion: Azure Entra ID](https://github.com/orgs/langfuse/discussions/4591)
- [Langfuse GitHub Discussion: RBAC with Azure SSO](https://github.com/orgs/langfuse/discussions/8740)

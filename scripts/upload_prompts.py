#!/usr/bin/env python3
"""
upload_prompts.py — Upload all prompt files to Langfuse Prompt Management.

Reads every .txt file in the prompts/ directory and creates (or updates) a
corresponding prompt in Langfuse. The prompt name is the filename without
the extension (e.g., lab01_extract_issues.txt → lab01_extract_issues).

Each prompt is labeled "production" by default so it can be fetched with:
    langfuse.get_prompt("lab01_extract_issues", label="production")

Usage:
    python scripts/upload_prompts.py                    # upload all
    python scripts/upload_prompts.py --label staging    # upload with "staging" label
    python scripts/upload_prompts.py --prefix lab01     # upload only lab01_* prompts
    python scripts/upload_prompts.py --list             # list all prompts in Langfuse
    python scripts/upload_prompts.py --dry-run          # preview without uploading

Requires LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST in .env.
"""

import argparse
import sys
import os
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
load_dotenv()

from langfuse import get_client

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


def get_prompt_files(prefix: str = "") -> list[Path]:
    """Return sorted list of .txt prompt files, optionally filtered by prefix."""
    files = sorted(PROMPTS_DIR.glob("*.txt"))
    if prefix:
        files = [f for f in files if f.stem.startswith(prefix)]
    return files


def upload_prompts(label: str = "production", prefix: str = "", dry_run: bool = False):
    """Upload prompt files to Langfuse."""
    langfuse = get_client()
    files = get_prompt_files(prefix)

    if not files:
        print(f"No .txt files found in {PROMPTS_DIR}" +
              (f" with prefix '{prefix}'" if prefix else ""))
        return

    print(f"Uploading {len(files)} prompts to Langfuse (label: {label})")
    print(f"Source: {PROMPTS_DIR}")
    print()

    uploaded = 0
    skipped = 0

    for f in files:
        name = f.stem
        content = f.read_text(encoding="utf-8").strip()

        if not content:
            print(f"  SKIP  {name} (empty file)")
            skipped += 1
            continue

        if dry_run:
            print(f"  DRY   {name} ({len(content)} chars)")
            continue

        try:
            langfuse.create_prompt(
                name=name,
                prompt=content,
                labels=[label],
            )
            print(f"  OK    {name} ({len(content)} chars)")
            uploaded += 1
        except Exception as e:
            error_msg = str(e)
            if "already exists" in error_msg.lower() or "409" in error_msg:
                # Prompt exists — create a new version
                try:
                    langfuse.create_prompt(
                        name=name,
                        prompt=content,
                        labels=[label],
                    )
                    print(f"  UPD   {name} ({len(content)} chars, new version)")
                    uploaded += 1
                except Exception as e2:
                    print(f"  ERR   {name}: {e2}")
            else:
                print(f"  ERR   {name}: {e}")

    langfuse.flush()
    print()
    if dry_run:
        print(f"Dry run complete: {len(files)} files would be uploaded.")
    else:
        print(f"Done: {uploaded} uploaded, {skipped} skipped.")
        print(f"Prompts are now available with label '{label}'.")
        print()
        print("To use them in scripts, set in .env:")
        print("  PROMPT_SOURCE=langfuse")


def list_prompts():
    """List all prompts currently in Langfuse."""
    langfuse = get_client()
    print("Prompts in Langfuse:")
    print()

    # List prompt files we know about
    files = get_prompt_files()
    found = 0
    missing = 0

    for f in files:
        name = f.stem
        try:
            prompt = langfuse.get_prompt(name, label="production")
            version = getattr(prompt, "version", "?")
            labels = getattr(prompt, "labels", [])
            text_preview = prompt.prompt[:60].replace("\n", " ") + "..."
            print(f"  OK    {name} (v{version}, labels={labels})")
            print(f"        {text_preview}")
            found += 1
        except Exception:
            print(f"  MISS  {name} (not in Langfuse)")
            missing += 1

    print()
    print(f"Found: {found}, Missing: {missing}")
    if missing > 0:
        print("Run 'python scripts/upload_prompts.py' to upload missing prompts.")


def main():
    parser = argparse.ArgumentParser(
        description="Upload prompt files to Langfuse Prompt Management"
    )
    parser.add_argument(
        "--label", default="production",
        help="Label to assign to uploaded prompts (default: production)"
    )
    parser.add_argument(
        "--prefix", default="",
        help="Only upload prompts whose filename starts with this prefix (e.g., lab01)"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Preview what would be uploaded without actually uploading"
    )
    parser.add_argument(
        "--list", action="store_true", dest="list_mode",
        help="List all prompts in Langfuse (check which are uploaded)"
    )

    args = parser.parse_args()

    if args.list_mode:
        list_prompts()
    else:
        upload_prompts(label=args.label, prefix=args.prefix, dry_run=args.dry_run)


if __name__ == "__main__":
    main()

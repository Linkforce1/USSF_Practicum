"""
Quick smoke test for SkillCorner API access.

Usage:
    python3 scripts/skillcorner_api_smoketest.py

Loads SKILLCORNER_EMAIL / SKILLCORNER_PASSWORD from a .env file in the
project root (see .env.example -- copy it to .env and fill in your own
credentials). Falls back to an interactive prompt if either is missing,
so it still works without a .env file.

Then hits a couple of lightweight, read-only endpoints to confirm your
Basic Auth credentials work.

Requires: pip3 install requests python-dotenv
"""

import getpass
import os
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv

BASE_URL = "https://skillcorner.com/api"

# Endpoints that should be cheap/fast to call and don't require any
# query parameters, just to confirm auth + connectivity.
SMOKE_ENDPOINTS = [
    "/competition_editions/",
    "/matches/",
]


def get_credentials():
    # Look for a .env file in the project root (one level up from this
    # script's folder) as well as the current working directory.
    project_root = Path(__file__).resolve().parent.parent
    load_dotenv(project_root / ".env")
    load_dotenv()  # also picks up ./.env if run from elsewhere

    email = os.environ.get("SKILLCORNER_EMAIL")
    password = os.environ.get("SKILLCORNER_PASSWORD")

    if not email:
        email = input("GT email: ").strip()
    if not password:
        password = getpass.getpass("SkillCorner password (from the deck): ")

    return email, password


def main():
    email, password = get_credentials()

    session = requests.Session()
    session.auth = (email, password)

    ok = True
    for endpoint in SMOKE_ENDPOINTS:
        url = f"{BASE_URL}{endpoint}"
        try:
            resp = session.get(url, timeout=15)
        except requests.RequestException as e:
            print(f"[FAIL] {endpoint} -> network error: {e}")
            ok = False
            continue

        if resp.status_code == 200:
            try:
                data = resp.json()
                count = data.get("count") if isinstance(data, dict) else None
                print(f"[OK]   {endpoint} -> 200 (count={count})")
            except ValueError:
                print(f"[OK]   {endpoint} -> 200 (non-JSON body)")
        elif resp.status_code in (401, 403):
            print(f"[FAIL] {endpoint} -> {resp.status_code} {resp.reason} "
                  f"(check email/password or account access)")
            ok = False
        else:
            print(f"[WARN] {endpoint} -> {resp.status_code} {resp.reason}")
            ok = False

    print()
    if ok:
        print("All good — your credentials authenticate successfully against the API.")
    else:
        print("Something didn't pass — see details above.")
        sys.exit(1)


if __name__ == "__main__":
    main()

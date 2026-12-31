"""
DermaVision AI V17 — Local User Provisioning CLI.
Creates or updates scrypt-hashed local users (admin / researcher / viewer)
in artifacts/auth/users.json without embedding default credentials in source code.

Usage:
  cd "c:\\IMPLEMENTAION LEVEL OF WORK\\Dermavision AI"
  .\\.venv\\Scripts\\python.exe scripts/create_user.py --email admin@local.research --role admin --name "Admin Researcher"
"""

from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.security import save_user_record, get_users_file_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Create or update a local DermaVision AI user.")
    parser.add_argument("--email", required=True, help="Account email address")
    parser.add_argument("--role", default="researcher", choices=["admin", "researcher", "viewer"], help="RBAC role")
    parser.add_argument("--name", default="DermaVision Researcher", help="Display name")
    parser.add_argument("--institution", default="DermaVision Research Workspace", help="Institution name")
    parser.add_argument("--password", default=None, help="Password (prompts interactively if omitted)")
    args = parser.parse_args()

    password = args.password
    if not password:
        password = getpass.getpass("Enter password (min 8 characters): ")
        confirm = getpass.getpass("Confirm password: ")
        if password != confirm:
            print("[ERROR] Passwords do not match.")
            return 1

    try:
        profile = save_user_record(
            email=args.email,
            password=password,
            role=args.role,
            name=args.name,
            institution=args.institution,
        )
    except ValueError as exc:
        print(f"[ERROR] {exc}")
        return 1

    print(f"[SUCCESS] Provisioned user '{profile['email']}' with role '{profile['role']}'.")
    print(f"[Store]   Saved scrypt-hashed credentials to: {get_users_file_path()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

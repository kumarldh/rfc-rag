"""Generate a SHA-256 password hash for AUTH_PASSWORD_HASH in .env."""

import hashlib
import sys

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m scripts.hash_password <password>")
        sys.exit(1)
    pw = sys.argv[1]
    h = hashlib.sha256(pw.encode()).hexdigest()
    print(f"AUTH_PASSWORD_HASH={h}")

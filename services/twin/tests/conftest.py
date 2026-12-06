import os

# Application tests exercise the local demo unless a test explicitly enables real auth.
os.environ.setdefault("LOKA_TWIN_AUTH_MODE", "demo")

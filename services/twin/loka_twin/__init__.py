"""Loka twin backend — the ledger a twin's judgement is kept in.

The platform's ontology grader stops at R2 and says why: an ontology can say who may seal a
judgement, but only a ledger can say whether anyone did. This package is that ledger.
"""

from .app import app

__all__ = ["app"]
__version__ = "0.1.0"

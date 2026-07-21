"""HuggingFace Spaces entry shim — the app lives in ``wcmbot.app``
(``python -m wcmbot.app.main`` is the canonical local entry)."""

from wcmbot.app.main import main

if __name__ == "__main__":
    main()

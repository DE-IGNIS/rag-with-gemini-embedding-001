"""
app.py
==============
Backward-compatibility shim.

The implementation has been refactored into the `rag/` package for
better readability and maintainability.  This file delegates to `main.py`
so that existing invocations of `python rag_minimal.py` continue to work.

New entry point:
    python main.py
"""

from main import main

if __name__ == "__main__":
    main()

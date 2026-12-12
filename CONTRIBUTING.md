# Contributing

Thanks for considering a contribution.

1. Use CPython 3.10–3.13 and create a virtual environment.
2. Install project dependencies with `python -m pip install -r requirements.txt`.
3. Keep changes focused and preserve the webcam application’s existing behavior.
4. Add or update tests for behavior changes. Synthetic tests should not require
   a webcam or network access.
5. Before submitting, run:

   ```powershell
   python -m unittest discover -s tests -v
   python -m compileall -q src tests main.py
   ```

Please include a concise description of the change, how it was tested, and any
known limitations.

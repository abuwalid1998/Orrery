"""``python -m orrery`` — same as the ``orrery`` command (works even when pip's Scripts folder is not on PATH)."""

from .cli import app

if __name__ == "__main__":
    app(prog_name="orrery")

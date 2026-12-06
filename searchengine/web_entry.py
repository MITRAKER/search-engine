"""Where searchengine-web starts: outside the web package, which needs the web extra.

The command itself is ``searchengine.web.cli``. That package imports FastAPI
as soon as it loads, so without the web extra, starting there would end in a
traceback before any argument is read, even ``--help``. The console script
starts here instead, and imports the package only inside main().

This is a module of its own, not a part of ``searchengine.cli``, because the
web package imports ``searchengine.cli``: an import back from there would
make a cycle.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from typing import Final

# What searchengine.web imports from outside the standard library: the web
# extra, FastAPI and uvicorn, and what FastAPI brings with it. When one of
# them is missing, the extra is not installed.
_WEB_PACKAGES: Final = frozenset({"fastapi", "pydantic", "pydantic_core", "starlette", "uvicorn"})


def main(argv: Sequence[str] | None = None) -> int:
    """Run searchengine-web, or say in one line that it needs the web extra."""
    try:
        from .web.cli import main as serve  # noqa: PLC0415
    except ModuleNotFoundError as error:
        if error.name not in _WEB_PACKAGES:
            raise  # one of our own modules is missing: a broken install, not the extra
        print(
            "searchengine-web: error: the search page needs the web extra: "
            "pip install 'searchengine-from-scratch[web]'",
            file=sys.stderr,
        )
        return 1
    return serve(argv)


if __name__ == "__main__":
    sys.exit(main())

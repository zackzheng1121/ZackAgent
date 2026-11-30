"""Command-line entry point: ``zackagent hardware`` / ``zackagent serve``."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from zackagent.config import Settings
from zackagent.hardware import detect_hardware
from zackagent.netutil import is_loopback_host

NON_LOOPBACK_WARNING = (
    "WARNING: binding to non-loopback address {host!r}. The API has no "
    "authentication yet; anyone who can reach this address can run the agent "
    "and read stored runs. Do not expose it to untrusted networks."
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="zackagent")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("hardware", help="print detected hardware as JSON")
    serve = sub.add_parser("serve", help="run the local HTTP API")
    serve.add_argument("--host", default=None, help="bind address (default 127.0.0.1)")
    serve.add_argument("--port", type=int, default=None)

    args = parser.parse_args(argv)
    settings = Settings.from_env()

    if args.command == "hardware":
        print(json.dumps(detect_hardware().to_dict(), indent=2, ensure_ascii=False))
        return 0

    if args.command == "serve":
        host = args.host or settings.api_host
        warn_if_exposed(host)
        _serve(settings, host, args.port or settings.api_port)
        return 0
    return 1  # pragma: no cover


def warn_if_exposed(host: str) -> bool:
    """Print a warning to stderr if ``host`` is not loopback. Returns True if warned."""
    if is_loopback_host(host):
        return False
    print(NON_LOOPBACK_WARNING.format(host=host), file=sys.stderr)
    return True


def _serve(settings: Settings, host: str, port: int) -> None:  # pragma: no cover - starts a server
    import uvicorn

    from zackagent.api import build_default_app

    uvicorn.run(build_default_app(settings), host=host, port=port)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

from __future__ import annotations

import argparse


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Agent Composer local web UI")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default localhost)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port")
    parser.add_argument(
        "--no-reload",
        action="store_true",
        help="Disable auto-reload (enabled by default so code fixes apply without restart)",
    )
    args = parser.parse_args(argv)

    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "uvicorn is required for the web UI. Install with: pip install -e '.[web]'"
        ) from exc

    print(f"Agent Composer UI: http://{args.host}:{args.port}/")
    uvicorn.run(
        "agent_composer.web.app:app",
        host=args.host,
        port=args.port,
        reload=not args.no_reload,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

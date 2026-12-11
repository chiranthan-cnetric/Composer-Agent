from __future__ import annotations

import argparse
import sys
from pathlib import Path

from agent_composer.config import Config
from agent_composer.planning.pipeline import compose_workflow


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="agent_composer",
        description="Compose an importable n8n commerce workflow from a plain-English request.",
    )
    parser.add_argument("request", nargs="?", help="Plain-English commerce automation request")
    parser.add_argument("--out", "-o", required=True, help="Output workflow JSON path")
    parser.add_argument("--contract", action="append", default=[], help="Extra local contract YAML")
    parser.add_argument("--openapi", action="append", default=[], help="Local OpenAPI JSON to merge")
    parser.add_argument("--no-import-check", action="store_true", help="Skip optional n8n probe")
    parser.add_argument(
        "--answer", action="append", default=[],
        help="Answer to the next clarification question (repeatable, for non-interactive runs)",
    )
    args = parser.parse_args(argv)

    request = args.request
    interactive = sys.stdin.isatty()
    if not request:
        if not interactive:
            print("Error: request is required in non-interactive mode", file=sys.stderr)
            return 2
        request = input("Commerce automation request: ").strip()
        if not request:
            print("Error: empty request", file=sys.stderr)
            return 2

    out_path = Path(args.out)
    existing = out_path.read_bytes() if out_path.exists() else None

    scripted = list(args.answer)

    def ask(question: str) -> str:
        print(f"Composer asks: {question}", file=sys.stderr)
        if scripted:
            answer = scripted.pop(0)
            print(f"> {answer}", file=sys.stderr)
            return answer
        try:
            return input("> ").strip()
        except EOFError:
            return ""

    cfg = Config.from_env()
    try:
        result = compose_workflow(
            request,
            out_path,
            config=cfg,
            extra_contracts=[Path(p) for p in args.contract],
            openapi_paths=[Path(p) for p in args.openapi],
            ask=ask if (interactive or scripted) else None,
            run_import_check=not args.no_import_check,
        )
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        _restore(out_path, existing)
        return 1

    _print_trace(result)
    if not result.ok:
        if result.clarification:
            print(f"Clarification needed: {result.clarification.question}", file=sys.stderr)
            if result.clarification.missing_contract:
                print(
                    f"Missing contract: {result.clarification.missing_contract}",
                    file=sys.stderr,
                )
        if result.errors:
            for err in result.errors:
                print(f"Error: {err}", file=sys.stderr)
        _restore(out_path, existing)
        return 1

    print(result.output_path)
    print(
        f"static_validation={result.static_validation} import_check={result.import_check}",
        file=sys.stderr,
    )
    return 0


def _print_trace(result) -> None:
    print(f"compiler_path={result.compiler_path}", file=sys.stderr)
    for call in result.model_calls:
        print(
            f"model_call analyzer={call.analyzer} model={call.model} result={call.result_type} "
            f"prompt_tokens={call.prompt_tokens} generated_tokens={call.generated_tokens} "
            f"duration_ms={call.duration_ms} response_sha={call.response_sha}",
            file=sys.stderr,
        )
    if result.state:
        for d in result.state.decisions.values():
            print(f"decision {d.role}: {d.integration} / {d.capability} ({d.source}) — {d.reason}", file=sys.stderr)


def _restore(path: Path, existing: bytes | None) -> None:
    """Ensure failed runs do not leave a new/changed output file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    if tmp.exists():
        tmp.unlink()
    if existing is None:
        if path.exists():
            path.unlink()
    else:
        # If somehow replaced, restore — compose only replaces on success, but be safe.
        if path.exists() and path.read_bytes() != existing:
            path.write_bytes(existing)


if __name__ == "__main__":
    raise SystemExit(main())

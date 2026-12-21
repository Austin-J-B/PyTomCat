"""Offline challenge audit; captures proposed writes, never calls feeding APIs.

Run with the bot environment: .venv/Scripts/python scripts/audit_feeding_parser.py
Cases are synthetic challenges, not an estimate of production error rates.
"""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=ROOT / "docs/research/feeding_completion_cases.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    corpus = json.loads(args.cases.read_text(encoding="utf-8"))
    output = args.output.resolve()
    sys.path.insert(0, str(ROOT))

    # Disable .env loading and network access before importing any bot module.
    import dotenv
    dotenv.load_dotenv = lambda *a, **kw: False

    def no_network(*a, **kw):
        raise RuntimeError("Network disabled in offline feeding audit")

    # Windows asyncio builds its internal socketpair through a loopback connect.
    original_connect = socket.socket.connect
    def offline_connect(sock, address):
        if isinstance(address, tuple) and address[0] in {"127.0.0.1", "::1"}:
            return original_connect(sock, address)
        return no_network()
    socket.socket.connect = offline_connect
    socket.create_connection = no_network
    with tempfile.TemporaryDirectory(prefix="feeding-audit-") as scratch:
        previous_cwd = Path.cwd()
        os.chdir(scratch)
        os.environ["TOMCAT_LOG_DIR"] = str(Path(scratch) / "logs")
        try:
            import _test_support  # noqa: F401
            import tomcat.stations as stations
            stations.STATIONS_PATH = Path(scratch) / "stations.ndjson"
            stations.STATIONS_LEGACY_PATH = Path(scratch) / "stations.json"
            stations.STATIONS_PATH.write_text(json.dumps({
                "effective_from": "1970-01-01", "stations": corpus["stations"]
            }) + "\n", encoding="utf-8")
            stations._VERSIONS_CACHE = None
            import tomcat.aliases as aliases
            aliases._kick_dyn_alias_refresh = lambda: None
            aliases._FALLBACK_CSV_PATHS = []
            from tomcat import intent_router as routing
            from tomcat.config import settings
            settings.ch_feeding_team = 90001
            settings.allowed_feeding_channel_ids = [90001]
            settings.ch_sandbox = None
            routing.is_officer = lambda *a, **kw: False

            class FrozenDatetime(datetime):
                @classmethod
                def now(cls, tz=None):
                    fixed = datetime.fromisoformat(corpus["clock"])
                    return fixed.astimezone(tz) if tz else fixed.replace(tzinfo=None)

            routing.datetime = FrozenDatetime
            results = asyncio.run(audit(corpus, routing))
            report = {
                "provenance": corpus["provenance"],
                "clock": corpus["clock"],
                "scope": "Actual handle_message path with stubbed _dispatch and feeding writer; candidate writes only, not sheet success",
                "summary": {
                    "cases": len(results),
                    "exact_matches": sum(r["exact"] for r in results),
                    "extra_station_date_pairs": sum(len(r["extra"]) for r in results),
                    "missing_station_date_pairs": sum(len(r["missing"]) for r in results),
                },
                "results": results,
            }
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(report["summary"]))
            print(f"Report: {output}")
        finally:
            os.chdir(previous_cwd)


async def audit(corpus, routing):
    results = []
    for case in corpus["cases"]:
        router = routing.IntentRouter()
        observed = set()

        async def capture(event, ctx):
            if event.type == "feed_update":
                for station in event.stations or [event.station]:
                    for day in event.dates or [router._today()]:
                        observed.add((station, day))

        # Both normal dispatch and early photo-pairing paths are intercepted.
        router._dispatch = lambda event, message, ctx: capture(event, ctx)
        routing.feeding.handle_feed_update_event = capture
        for index, step in enumerate(case["messages"]):
            channel = SimpleNamespace(id=90001, name="feeding-team")
            user = SimpleNamespace(id=step.get("user", 777), name="synthetic", roles=[], bot=False)
            attachments = [SimpleNamespace(id=4242, content_type="image/png")] if step.get("image") else []
            message = SimpleNamespace(id=9100000 + index, content=step["text"], channel=channel,
                                      author=user, attachments=attachments, mentions=[], reference=None)
            await router.handle_message(message, {"channel": channel, "message": message, "author": user})
        errors = []
        # handle_message catches exceptions; audit must not count those as silence.
        from tomcat.logger import _close_log_handle, LOG_DIR_MACHINE
        _close_log_handle()
        for path in LOG_DIR_MACHINE.rglob("*.ndjson"):
            for line in path.read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                if record.get("name") == "intent_router_error":
                    errors.append(record.get("output"))
            path.unlink()
        if errors:
            raise RuntimeError(f"Audit case {case['id']} raised: {errors}")
        expected = {tuple(pair) for pair in case["expected"]}
        results.append({**case, "observed": sorted(observed), "extra": sorted(observed - expected),
                        "missing": sorted(expected - observed), "exact": observed == expected})
    return results


if __name__ == "__main__":
    main()

"""Run a local regression suite against an already loaded Hexa server."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def service_checks(comparison):
    """Incomplete or legacy timing evidence must never pass the service gates."""
    throughput = comparison.get("concurrent_ratio")
    latency = comparison.get("p95_ratio")
    return {"concurrent_throughput": throughput is not None and throughput >= 0.95,
            "concurrent_latency": latency is not None and 0 < latency <= 1.10}


def run(args):
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("HEXA_TEST_", "HEXA_REPLAY_", "HEXA_JUDGE_", "HEXA_CALIBRATE_"))}
    env.update(HEXA_TEST_PORT=str(args.port), PYTHONUTF8="1")
    status = {}

    def check(module, label, **options):
        with (root / (label + ".log")).open("x", encoding="utf-8") as log:
            proc = subprocess.run([sys.executable, "-m", "unittest", f"serve.tests.test_{module}.Live"],
                                  env=dict(env, **options), stdout=log, stderr=subprocess.STDOUT)
        path = root / (label + ".json")
        status[label] = proc.returncode == 0 and path.is_file()
        print(label, "PASS" if status[label] else "FAIL", flush=True)

    replay = dict(HEXA_REPLAY_MODEL=args.model, HEXA_REPLAY_REPORT=str(root / "replay.json"),
                  HEXA_REPLAY_QUICK=str(int(args.quick)))
    if args.baseline:
        replay["HEXA_REPLAY_BASELINE"] = str(args.baseline)
    if args.reference:
        replay["HEXA_REPLAY_REFERENCE"] = str(args.reference / "replay.json")
    if args.judge_model or args.save_answers:
        replay["HEXA_REPLAY_ANSWERS"] = str(root / "answers.json")
    check("replay", "replay", **replay)
    summary = {"profile": args.profile, "checks": status, "quick": args.quick, "speed_checked": bool(args.baseline),
               "restart_checked": bool(args.reference)}
    if (root / "replay.json").is_file():
        report = json.loads((root / "replay.json").read_text(encoding="utf-8"))
        summary["timings"] = {k: report.get(k) for k in ("weighted_decode_tps", "total_seconds", "comparison")}
        summary["workloads"] = report.get("workloads")
        if args.baseline:
            if args.profile == "service":
                status.update(service_checks(report.get("comparison", {})))
            ratio = report.get("comparison", {}).get("elapsed_ratio")
            status["wall_time"] = ratio is not None and ratio <= args.max_elapsed_ratio
    if not args.quick:
        for label in ("extended", "transfer"):
            opts = dict(HEXA_TEST_MODEL=args.model, HEXA_TEST_TARGETED="1", HEXA_TEST_STRICT="1",
                        HEXA_TEST_EXTENDED="1", HEXA_TEST_TRANSFER=str(int(label == "transfer")),
                        HEXA_TEST_REPORT=str(root / (label + ".json")))
            if args.reference:
                reference = args.reference / (label + ".json")
                order = json.loads(reference.read_text(encoding="utf8"))["order"]
                if order not in (["off", "auto"], ["auto", "off"]):
                    raise ValueError(f"invalid filter order in {reference}")
                opts.update(HEXA_TEST_REVERSE=str(int(order[0] == "off")), HEXA_TEST_REFERENCE=str(reference))
            check("multilingual", label, **opts)
    if args.judge_model:
        check("semantic", "judge", HEXA_JUDGE_MODEL=args.judge_model, HEXA_JUDGE_PORT=str(args.judge_port),
              HEXA_JUDGE_ANSWERS=str(root / "answers.json"), HEXA_JUDGE_REPORT=str(root / "judge.json"))
        if not args.require_judge:
            summary["advisory_judge"] = status.pop("judge")
        path = root / "judge.json"
        summary["judge_status"] = json.loads(path.read_text(encoding="utf8"))["status"] if path.exists() else "error"
    summary["passed"] = all(status.values())
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))
    return 0 if summary["passed"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--profile", choices=("replay", "service"), default="replay",
                        help="service additionally requires concurrent throughput and p95 against a full baseline")
    parser.add_argument("--baseline", type=Path, help="speed baseline replay.json")
    parser.add_argument("--reference", type=Path, help="first candidate output directory")
    parser.add_argument("--max-elapsed-ratio", type=float, default=1.10)
    parser.add_argument("--save-answers", action="store_true", help="save answers.json for offline grading")
    parser.add_argument("--require-judge", action="store_true", help="require a calibrated, passing semantic review")
    parser.add_argument("--judge-model")
    parser.add_argument("--judge-port", type=int)
    args = parser.parse_args()
    if args.profile == "service" and (not args.baseline or args.quick):
        parser.error("service requires a full run with --baseline")
    if args.require_judge and not args.judge_model:
        parser.error("--require-judge needs --judge-model and --judge-port")
    if bool(args.judge_model) != bool(args.judge_port):
        parser.error("supply both judge model and port")
    if not 0 < args.max_elapsed_ratio < float("inf"):
        parser.error("elapsed ratio must be positive and finite")
    if args.output.exists():
        parser.error("choose a new output directory")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())

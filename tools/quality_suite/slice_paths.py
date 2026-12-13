"""Teacher-forced Qwen4-35B slice diagnostic. See docs/models/qwen4-35b-a3b.md."""
import argparse
import json
import math
import subprocess
from pathlib import Path

from tools.evaluate_exact import fixtures, request_options

EOS = 248046


def inputs(pack):
    from serve.engine.modelfile import ModelFile, tokenizer_files
    from serve.models.qwen4 import Qwen4Template
    from serve.server import tokenizer_of

    tokenizer = tokenizer_of(tokenizer_files(ModelFile(str(pack))))
    template = Qwen4Template()
    instruction = request_options("qwen4", "none", 1024, True)["instructions"]
    if tokenizer.encode("<|im_end|>", parse_special=True) != [EOS]:
        raise ValueError("expected the Qwen4 end token")
    for form in ("slice", "indices"):
        for index, family, language, prompt, expected in fixtures(0, 12, form):
            if family != "code":
                continue
            messages = [dict(role="system", content=instruction), dict(role="user", content=prompt)]
            text, plain, cuts = template.render_spans(messages, enable_thinking=False, reasoning_effort="off")
            ids = tokenizer.encode(text, parse_special=True, plain=plain, cuts=cuts)
            yield dict(form=form, index=index, language=language, expected=expected, ids=ids,
                       answer=tokenizer.encode(expected), prompt=prompt)


def native(rows, engine, pack, output, cache):
    """Each GEN must complete before the next command, including QUIT."""
    if output.exists():
        raise FileExistsError(output)
    profile = Path(__file__).resolve().parents[2] / "docs/configuration/qwen4-35b.prof"
    command = [str(engine.resolve()), "--serve", "--model", str(pack), "--gpu", "0",
               "--max-context", "8192", "--prompt-cache", "0", "--ppl-out", str(output),
               "--expert-cache", str(cache), "--expert-profile", str(profile), "--kv", "int8",
               "--spec", "0", "--reproducible", "--diag-tier-frozen", "--adapt-swaps", "0",
               "--peer-adapt-swaps", "0", "--prefill-cpu-share", "0"]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as process:
        def wait_for(prefix):
            for line in process.stdout:
                if line.startswith("ERR"):
                    raise RuntimeError(line.strip())
                if line.startswith(prefix):
                    return
            raise RuntimeError(f"engine stopped before {prefix}")

        try:
            wait_for("READY")
            for row in rows:
                ids = row["ids"] + row["answer"] + [EOS]
                start = len(row["ids"]) - 1
                process.stdin.write(f"GEN 1 score={start} score_top=8 ppl_t=3 " + ",".join(map(str, ids)) + "\n")
                process.stdin.flush()
                wait_for("DONE")
            process.stdin.write("QUIT\n")
            process.stdin.flush()
            if process.wait(timeout=60):
                raise RuntimeError("engine failed during shutdown")
        finally:
            if process.poll() is None:
                process.kill()


def compare(rows, reference, lines):
    """Align positions and targets before considering either model's predictions."""
    lines = iter(lines)
    results = []
    for row, ref in zip(rows, reference, strict=True):
        if any(ref.get(key) != value for key, value in row.items()):
            raise ValueError("reference prompt or token IDs differ")
        positions = []
        targets = row["answer"] + [EOS]
        for j, (target, score) in enumerate(zip(targets, ref["scores"], strict=True)):
            fields = next(lines, "").split()
            if (len(fields) < 5 or int(fields[0]) != len(row["ids"]) - 1 + j
                    or int(fields[1]) != target or score["target"] != target):
                raise ValueError("missing or misaligned score row")
            picks = [entry.split(":") for entry in fields[4:]]
            native_id = int(max(picks, key=lambda item: float(item[1]))[0])
            if not all(math.isfinite(x) and x <= 0 for x in
                       [float(fields[2]), score["lp"], *(float(item[1]) for item in picks)]):
                raise ValueError("invalid log probability")
            positions.append(dict(gold=target, bf16=score["top"][0], hexa=native_id,
                                  bf16_logp=score["lp"], hexa_logp=float(fields[2])))
        results.append(dict(form=row["form"], index=row["index"], language=row["language"],
                            bf16=all(p["bf16"] == p["gold"] for p in positions),
                            hexa=all(p["hexa"] == p["gold"] for p in positions), positions=positions))
    if not results or next(lines, None) is not None:
        raise ValueError("empty comparison or extra native scores")
    summary = {}
    for form in sorted({item["form"] for item in results}):
        group = [item for item in results if item["form"] == form]
        summary[form] = dict(total=len(group), bf16=sum(r["bf16"] for r in group),
                             hexa=sum(r["hexa"] for r in group),
                             both_wrong=sum(not r["hexa"] and not r["bf16"] for r in group),
                             both_correct=sum(r["hexa"] and r["bf16"] for r in group))
    return dict(summary=summary, rows=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--engine", type=Path, help="run the native engine instead of reading an existing TSV")
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--expert-cache", type=int, default=4992)
    args = parser.parse_args()
    if args.report.exists():
        parser.error("choose a fresh report path")
    rows = list(inputs(args.pack))
    reference = json.loads(args.reference.read_text(encoding="utf8"))
    if args.engine:
        native(rows, args.engine, args.pack, args.scores, args.expert_cache)
    with args.scores.open(encoding="utf8") as lines:
        report = compare(rows, reference, lines)
    with args.report.open("x", encoding="utf8") as out:
        json.dump(report, out, indent=2)
    print(json.dumps(report["summary"]))


if __name__ == "__main__":
    main()

"""Grade replay explanations offline with a separate local Transformers checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path

from serve.tests.test_semantic import FACTS, INSTRUCTION, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--answers", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--gpu-gib", type=int, help="limit GPU weight placement and offload remaining layers to CPU")
    args = parser.parse_args()
    if args.gpu_gib is not None and args.gpu_gib < 1:
        parser.error("GPU memory budget must be positive")
    if args.report.exists():
        parser.error("choose a new report file")
    raw = args.answers.read_bytes()
    answers = json.loads(raw)
    if (not isinstance(answers, dict) or set(answers) != set(FACTS)
            or not all(isinstance(v, str) and v.strip() for v in answers.values())):
        parser.error("expected a nonempty answer for each replay language")
    if not args.checkpoint.is_dir():
        parser.error("checkpoint must be a local directory")

    import torch
    import transformers

    tokenizer = transformers.AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    placement = {"device_map": "cuda:0"}
    if args.gpu_gib:
        from accelerate.utils import get_max_memory
        memory = get_max_memory()
        placement = {"device_map": "auto", "max_memory": {0: min(memory[0], args.gpu_gib << 30),
                                                            "cpu": memory["cpu"]}}
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.checkpoint, local_files_only=True, dtype=torch.bfloat16, **placement,
        attn_implementation="eager").eval()

    @torch.inference_mode()
    def ask(data):
        messages = [{"role": "system", "content": INSTRUCTION}, {"role": "user", "content": data}]
        inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False,
                                               tokenize=True, return_dict=True, return_tensors="pt").to("cuda:0")
        output = model.generate(**inputs, max_new_tokens=6, do_sample=False)
        return tokenizer.decode(output[0, inputs.input_ids.shape[-1]:], skip_special_tokens=True).strip()

    report = evaluate(answers, ask)
    report.update(checkpoint=args.checkpoint.name, answers_sha256=hashlib.sha256(raw).hexdigest(),
                  gpu_gib=args.gpu_gib, torch=torch.__version__, transformers=transformers.__version__)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(dict(status=report["status"], audit=report["audit"]["total"], grades=report["grades"])))
    return {"pass": 0, "missing_facts": 1, "uncalibrated": 2, "inconclusive": 2}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())

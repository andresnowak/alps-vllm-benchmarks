"""Tune vLLM's Triton fused_moe kernel configs for one expert shape, and check the gain.

Run it in the serving container (the run's EDF), on one node: `run` spreads the search over the
GPUs, keeps the best config per batch size, and times the config vLLM picks with and without the
tuned folder. A tuned folder reaches the servers through a `kind: layer` proposal with `files`
(scripts/harness.py), which sets VLLM_TUNED_CONFIG_FOLDER.

    python scripts/tune_fused_moe.py run --local-experts 64 --global-experts 256 --n 1920 --k 1792 \
        --topk 8 --dtype fp8_w8a8 --batch-sizes 1 2 4 ... 4096 --out <work folder>/moe-tune

The shape is the one in the server's "Using default MoE config ... E=<local experts>,N=<n>,..."
warning; K is the hidden size that reaches the experts (Apertus2: moe_latent_size). With expert
parallelism, routing picks top-k of all global experts and only the local ones are computed, as on
one rank. M is the rows of one MoE call on one rank: up to the step budget for prefill, and the
gathered tokens for an all-gather EP decode.

Adapted from vLLM v0.31.0 benchmarks/kernels/benchmark_moe.py, without Ray: one process per GPU,
each walks its own share of the search space (config index % workers == worker), so every config
is compiled once. Routing runs outside the timed CUDA graph; activations are quantized dynamically,
as served. The activation kernel is SiLU; it does not change which GEMM config is best.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from itertools import product
from pathlib import Path
from typing import Any

DTYPES = ("fp8_w8a8", "bf16")
DEFAULT_M = [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 256, 512, 1024, 1536, 2048, 3072, 4096]
CONFIG_KEYS = ["BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_M", "num_warps", "num_stages"]
SMEM_BYTES = 232448  # H100/GH200 dynamic shared memory per block
SCREEN = 2.0  # drop a config after one replay when it is this much slower than the best so far
TARGET_MS = 150.0  # tune: measure at least this much GPU time per config


def search_space(dtype: str, block: list[int] | None) -> list[dict[str, int]]:
    """Upstream's compute-bound space, without configs that do not tile the weight blocks or fit in
    shared memory (A and B tiles, one buffer per stage)."""
    elem = 1 if dtype == "fp8_w8a8" else 2
    space = []
    for bm, bn, bk, gm, nw, ns in product(
        [16, 32, 64, 128, 256], [32, 64, 128, 256], [64, 128, 256], [1, 16, 32, 64], [4, 8], [2, 3, 4, 5]
    ):
        if block and not ((bn % block[0] == 0 or block[0] % bn == 0) and (bk % block[1] == 0 or block[1] % bk == 0)):
            continue
        if ns * (bm + bn) * bk * elem > SMEM_BYTES:
            continue
        space.append(dict(zip(CONFIG_KEYS, (bm, bn, bk, gm, nw, ns), strict=True)))
    return space


def config_key(cfg: dict[str, int]) -> str:
    return json.dumps({k: cfg[k] for k in sorted(cfg)}, sort_keys=True)


def best_per_m(rows: list[dict[str, Any]], top: int) -> dict[int, list[dict[str, int]]]:
    """The `top` fastest configs per M from tune rows (us <= 0 is screened out, inf failed)."""
    timed: dict[int, list[tuple[float, str]]] = {}
    for row in rows:
        if 0 < row["us"] < float("inf"):
            timed.setdefault(int(row["M"]), []).append((row["us"], config_key(row["config"])))
    return {m: [json.loads(k) for _, k in sorted(set(v))[:top]] for m, v in sorted(timed.items())}


def config_table(best: dict[int, dict[str, int]], triton_version: str) -> dict[str, Any]:
    """The file format of vLLM's fused_moe configs (upstream save_configs)."""
    return {"triton_version": triton_version, **{str(m): {k: best[m][k] for k in CONFIG_KEYS} for m in sorted(best)}}


def read_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    if path.is_file():
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a line cut off by a stopped job; resuming times it again
    return rows


class Bench:
    def __init__(self, a: argparse.Namespace, seed: int) -> None:
        import torch
        from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig

        self.torch, self.a = torch, a
        torch.set_default_device("cuda")
        torch.manual_seed(seed)
        e, n, k = a.local_experts, a.n, a.k
        if a.dtype == "fp8_w8a8":
            fp8 = torch.float8_e4m3fn
            self.w1 = torch.randn(e, 2 * n, k, dtype=torch.float16).to(fp8)
            self.w2 = torch.randn(e, k, n, dtype=torch.float16).to(fp8)
            bn, bk = a.block_shape
            w1s = torch.rand(e, -(-2 * n // bn), -(-k // bk), dtype=torch.float32) * 1e-2
            w2s = torch.rand(e, -(-k // bn), -(-n // bk), dtype=torch.float32) * 1e-2
            self.qc = FusedMoEQuantConfig.make(quant_dtype=fp8, w1_scale=w1s, w2_scale=w2s, block_shape=a.block_shape)
        else:
            self.w1 = torch.randn(e, 2 * n, k, dtype=torch.bfloat16) / 10
            self.w2 = torch.randn(e, k, n, dtype=torch.bfloat16) / 10
            self.qc = None
        self.expert_map = None
        if a.local_experts != a.global_experts:
            self.expert_map = torch.full((a.global_experts,), -1, dtype=torch.int32)
            self.expert_map[:e] = torch.arange(e, dtype=torch.int32)

    def set_m(self, m: int, iters: int) -> None:
        from vllm.model_executor.layers.fused_moe import fused_topk

        torch = self.torch
        self.iters = iters
        self.x = torch.randn(m, self.a.k, dtype=torch.bfloat16)
        gating = torch.randn(iters, m, self.a.global_experts, dtype=torch.float32)
        picks = [fused_topk(self.x, gating[i], self.a.topk, renormalize=True)[:2] for i in range(iters)]
        self.all_w = torch.stack([w for w, _ in picks])
        self.all_ids = torch.stack([ids for _, ids in picks])
        self.tw, self.ti = self.all_w[0].clone(), self.all_ids[0].clone()

    def prepare(self, i: int) -> None:
        self.tw.copy_(self.all_w[i])
        self.ti.copy_(self.all_ids[i])

    def run(self, cfg: dict[str, int]) -> Any:
        from vllm.model_executor.layers.fused_moe import override_config
        from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts

        kwargs = {"quant_config": self.qc} if self.qc is not None else {}
        with override_config(cfg):
            return fused_experts(self.x, self.w1, self.w2, self.tw, self.ti, global_num_experts=self.a.global_experts,
                                 expert_map=self.expert_map, **kwargs)

    def time(self, cfg: dict[str, int], best_us: float | None = None, adaptive: bool = False) -> float | None:
        """Mean us per fused_experts call in a CUDA graph of 10 calls; None if screened out."""
        torch = self.torch
        self.prepare(0)
        self.run(cfg)  # JIT compile and warm up
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(10):
                self.run(cfg)
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        try:
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            first_ms = start.elapsed_time(end)
            if best_us is not None and first_ms * 100 > SCREEN * best_us:
                return None
            iters = min(self.iters, max(3, int(TARGET_MS / max(first_ms, 1e-3)) + 1)) if adaptive else self.iters
            for _ in range(3):
                graph.replay()
            total = 0.0
            for i in range(iters):
                self.prepare(i)
                torch.cuda.synchronize()
                start.record()
                graph.replay()
                end.record()
                end.synchronize()
                total += start.elapsed_time(end)
            return total / (iters * 10) * 1000
        finally:
            graph.reset()


def block(a: argparse.Namespace) -> list[int] | None:
    return a.block_shape if a.dtype == "fp8_w8a8" else None


def cmd_tune(a: argparse.Namespace) -> None:
    from vllm.triton_utils import triton

    space = search_space(a.dtype, block(a))
    if a.max_configs:
        space = space[:: max(1, len(space) // a.max_configs)][: a.max_configs]
    mine = [c for i, c in enumerate(space) if i % a.workers == a.worker]
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / f"tune-w{a.worker}.jsonl"
    done = {(int(r["M"]), config_key(r["config"])): r["us"] for r in read_rows(path)}
    print(f"[w{a.worker}] {len(space)} configs, {len(mine)} mine, {len(done)} timed before", flush=True)
    bench, prev_best = Bench(a, seed=a.worker), None
    with path.open("a") as f:
        for m in a.batch_sizes:
            t0 = time.time()
            bench.set_m(m, a.iters)
            order = sorted(mine, key=lambda c: c != prev_best)  # the last M's best first: a tight screen early
            best_us, best_cfg, failed, screened = None, None, 0, 0
            for cfg in order:
                us = done.get((m, config_key(cfg)))
                if us is None:
                    try:
                        us = bench.time(cfg, best_us, adaptive=True)
                    except triton.runtime.autotuner.OutOfResources:
                        us = float("inf")
                    except Exception as error:  # noqa: BLE001 - a config that does not compile is skipped
                        print(f"[w{a.worker}] M={m} {cfg}: {type(error).__name__}: {str(error)[:200]}", flush=True)
                        us = float("inf")
                    us = -1.0 if us is None else us
                    f.write(json.dumps({"M": m, "config": cfg, "us": us}) + "\n")
                    f.flush()
                failed += us == float("inf")
                screened += us < 0
                if 0 < us < float("inf") and (best_us is None or us < best_us):
                    best_us, best_cfg = us, cfg
            prev_best = best_cfg
            print(f"[w{a.worker}] M={m}: best {best_us} us {best_cfg} (failed {failed}, screened {screened}, "
                  f"{time.time() - t0:.0f} s)", flush=True)


def with_default(candidates: list[dict[str, int]], default: dict[str, int]) -> list[dict[str, int]]:
    """Add vLLM's default config, so the saved pick is never slower than it; a split-K default has
    no place in a config table (vLLM's tables leave SPLIT_K at 1)."""
    if default.get("SPLIT_K", 1) != 1:
        return candidates
    config = {k: default[k] for k in CONFIG_KEYS}
    return candidates if config in candidates else [*candidates, config]


def cmd_refine(a: argparse.Namespace) -> None:
    """Time the fastest candidates of every worker again, and vLLM's default, with more iterations;
    keep the best."""
    from vllm.model_executor.layers.fused_moe.fused_moe import get_default_config

    rows = [r for w in range(a.workers) for r in read_rows(a.out / f"tune-w{w}.jsonl")]
    candidates = best_per_m(rows, a.top)
    ms = [m for m in candidates if m in a.batch_sizes][a.worker :: a.workers]
    dtype = "fp8_w8a8" if a.dtype == "fp8_w8a8" else None
    bench, result = Bench(a, seed=100 + a.worker), {}
    for m in ms:
        bench.set_m(m, a.iters)
        default = get_default_config(m, a.local_experts, 2 * a.n, a.k, a.topk, dtype, block(a))
        timed = [(bench.time(c), c) for c in with_default(candidates[m], default)]
        us, cfg = min(timed, key=lambda t: t[0])
        result[m] = {"config": cfg, "us": us}
        print(f"[refine w{a.worker}] M={m}: {us:.2f} us {cfg}", flush=True)
    (a.out / f"refine-w{a.worker}.json").write_text(json.dumps(result, indent=1) + "\n")


def config_path(a: argparse.Namespace) -> Path:
    from vllm.model_executor.layers.fused_moe.fused_moe import get_config_file_name

    dtype = "fp8_w8a8" if a.dtype == "fp8_w8a8" else None
    return a.out / "configs" / get_config_file_name(a.local_experts, a.n, dtype, block(a))


def cmd_save(a: argparse.Namespace) -> None:
    from vllm.triton_utils import triton

    best = {}
    for w in range(a.workers):
        for m, r in json.loads((a.out / f"refine-w{w}.json").read_text()).items():
            best[int(m)] = r["config"]
    path = config_path(a)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config_table(best, triton.__version__), indent=4) + "\n")
    print(f"wrote {path} with {len(best)} batch sizes", flush=True)


def cmd_bench(a: argparse.Namespace) -> None:
    """Time the config vLLM picks for each M (the environment decides: default or tuned folder), and
    compare its output with vLLM's default config."""
    from vllm.model_executor.layers.fused_moe.fused_moe import (
        get_default_config,
        try_get_optimal_moe_config,
    )

    dtype = "fp8_w8a8" if a.dtype == "fp8_w8a8" else None
    bench, result = Bench(a, seed=7), {}
    for m in a.batch_sizes:
        bench.set_m(m, a.iters)
        cfg = try_get_optimal_moe_config(bench.w1.size(), bench.w2.size(), a.topk, dtype, m, block_shape=block(a))
        us = bench.time(cfg)
        default = get_default_config(m, a.local_experts, 2 * a.n, a.k, a.topk, dtype, block(a))
        bench.prepare(0)
        out, ref = bench.run(cfg).float(), bench.run(default).float()
        rel = ((out - ref).abs().max() / ref.abs().max().clamp_min(1e-6)).item()
        result[m] = {"config": cfg, "us": us, "max_rel_diff_vs_default": rel}
        print(f"[bench {a.label}] M={m}: {us:.2f} us rel_diff={rel:.1e} {cfg}", flush=True)
    (a.out / f"bench-{a.label}.json").write_text(json.dumps(result, indent=1) + "\n")


def summary(out: Path) -> dict[str, Any]:
    default = json.loads((out / "bench-default.json").read_text())
    tuned = json.loads((out / "bench-tuned.json").read_text())
    rows = [{"M": int(m), "default_us": default[m]["us"], "tuned_us": tuned[m]["us"],
             "speedup": default[m]["us"] / tuned[m]["us"], "max_rel_diff_vs_default": tuned[m]["max_rel_diff_vs_default"]}
            for m in default if m in tuned]
    return {"configs": sorted(str(p) for p in (out / "configs").glob("*.json")), "bench": sorted(rows, key=lambda r: r["M"])}


def shape_args(a: argparse.Namespace) -> list[str]:
    args = ["--local-experts", str(a.local_experts), "--global-experts", str(a.global_experts), "--n", str(a.n),
            "--k", str(a.k), "--topk", str(a.topk), "--dtype", a.dtype, "--out", str(a.out),
            "--batch-sizes", *map(str, a.batch_sizes)]
    return args + ["--block-shape", *map(str, a.block_shape)]


def cmd_run(a: argparse.Namespace) -> None:
    """All phases on this node: tune and refine on every GPU, save, then bench default and tuned."""
    gpus = a.gpus or [g for g in os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3").split(",") if g]
    logs = a.out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    me = [sys.executable, str(Path(__file__).resolve())]

    def phase(cmd: str, extra: list[str]) -> None:
        procs = []
        for worker, gpu in enumerate(gpus):
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
            log = (logs / f"{cmd}-w{worker}.log").open("w")
            procs.append(subprocess.Popen([*me, cmd, *shape_args(a), "--worker", str(worker), "--workers", str(len(gpus)),
                                           *extra], env=env, stdout=log, stderr=subprocess.STDOUT))
        if any(p.wait() for p in procs):
            raise SystemExit(f"{cmd} failed on a GPU; see {logs}/{cmd}-w*.log")

    t0 = time.time()
    phase("tune", ["--iters", str(a.iters)] + (["--max-configs", str(a.max_configs)] if a.max_configs else []))
    print(f"tune done in {time.time() - t0:.0f} s", flush=True)
    phase("refine", ["--iters", "100", "--top", str(a.top)])
    subprocess.run([*me, "save", *shape_args(a), "--workers", str(len(gpus))], check=True)
    folder = str(a.out / "configs")
    for label, env in (("default", {k: v for k, v in os.environ.items() if k != "VLLM_TUNED_CONFIG_FOLDER"}),
                       ("tuned", {**os.environ, "VLLM_TUNED_CONFIG_FOLDER": folder})):
        env["CUDA_VISIBLE_DEVICES"] = gpus[0]
        with (logs / f"bench-{label}.log").open("w") as log:
            subprocess.run([*me, "bench", *shape_args(a), "--iters", "100", "--label", label], env=env, check=True,
                           stdout=log, stderr=subprocess.STDOUT)
    result = summary(a.out)
    (a.out / "summary.json").write_text(json.dumps(result, indent=1) + "\n")
    for row in result["bench"]:
        print(f"M={row['M']:5d} default {row['default_us']:9.1f} us  tuned {row['tuned_us']:9.1f} us  "
              f"x{row['speedup']:.2f}  rel_diff {row['max_rel_diff_vs_default']:.1e}")
    print(f"configs: {', '.join(result['configs'])}; all done in {time.time() - t0:.0f} s", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    commands = {"run": cmd_run, "tune": cmd_tune, "refine": cmd_refine, "save": cmd_save, "bench": cmd_bench}
    for name in commands:
        s = sub.add_parser(name)
        s.add_argument("--local-experts", type=int, required=True, help="E in the config file name: experts on one rank")
        s.add_argument("--global-experts", type=int, required=True, help="experts routing picks from (all ranks)")
        s.add_argument("--n", type=int, required=True, help="N in the config file name: intermediate size on one rank")
        s.add_argument("--k", type=int, required=True, help="hidden size that reaches the experts")
        s.add_argument("--topk", type=int, required=True)
        s.add_argument("--dtype", choices=DTYPES, required=True)
        s.add_argument("--block-shape", type=int, nargs=2, default=[128, 128], help="weight scale blocks (fp8_w8a8)")
        s.add_argument("--batch-sizes", type=int, nargs="+", default=DEFAULT_M)
        s.add_argument("--out", type=Path, required=True)
        s.add_argument("--iters", type=int, default=20)
        s.add_argument("--worker", type=int, default=0)
        s.add_argument("--workers", type=int, default=1)
        s.add_argument("--top", type=int, default=6, help="refine: candidates per M")
        s.add_argument("--max-configs", type=int, default=0, help="tune: a spread subset of the space (smoke tests)")
        s.add_argument("--label", default="", help="bench: output name")
        s.add_argument("--gpus", nargs="+", help="run: GPU indices (default: CUDA_VISIBLE_DEVICES or 0-3)")
    a = p.parse_args()
    commands[a.cmd](a)


if __name__ == "__main__":
    main()

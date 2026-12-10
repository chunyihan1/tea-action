"""顺序训练队列：等前一个训练进程结束后，按顺序执行多组 (split, seed) 训练。

用途：figshare 开放集（LOCO）实验的训练矩阵串行补齐。GPU 显存只有 8G，
同时跑两个训练会 OOM，因此严格串行。

用法::

    python training/research/run_queue.py --runs S5:42,S1:43,S5:43,S1:44,S5:44
    python training/research/run_queue.py --wait-pid 15056 --runs S5:42,S1:43

日志：research_out/logs/<name>.log，队列自身日志 research_out/logs/queue.log
训练输出目录：research_out/runs_figshare/<name>（绝对路径，避免被 ultralytics
的 runs_dir 前缀污染成 runs/detect/research_out/...）
"""
from __future__ import annotations

import argparse
import ctypes
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = ROOT / "research_out" / "logs"
QUEUE_LOG = LOG_DIR / "queue.log"

STILL_ACTIVE = 259


def log(msg: str) -> None:
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with QUEUE_LOG.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def pid_alive(pid: int) -> bool:
    """Windows 下安全地判断进程是否存活（不使用 os.kill）。"""
    if pid <= 0:
        return False
    k32 = ctypes.windll.kernel32
    handle = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    try:
        code = ctypes.c_ulong()
        if not k32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return False
        return code.value == STILL_ACTIVE
    finally:
        k32.CloseHandle(handle)


def wait_pid(pid: int, poll: int = 60) -> None:
    log(f"等待训练进程 PID={pid} 结束 ...")
    while pid_alive(pid):
        time.sleep(poll)
    log(f"PID={pid} 已结束，开始执行队列")


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def commit_free_gb() -> float:
    """当前可用提交内存（GB）。非 Windows 或失败时返回一个大值。"""
    try:
        st = _MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return 999.0
        return st.ullAvailPageFile / 1024**3
    except Exception:  # noqa: BLE001
        return 999.0


def wait_memory(min_free_gb: float, timeout_min: float = 60.0, poll: int = 60) -> None:
    """提交内存不足时等待，避免训练在保存权重阶段因内存分配失败崩溃。"""
    deadline = time.time() + timeout_min * 60
    warned = False
    while commit_free_gb() < min_free_gb:
        if not warned:
            log(f"[等待内存] 可用提交 {commit_free_gb():.1f} GB < {min_free_gb:.1f} GB，最多等 {timeout_min:.0f} 分钟")
            warned = True
        if time.time() > deadline:
            log("[等待内存] 超时，仍继续启动（可能崩溃，队列会自动续训）")
            return
        time.sleep(poll)


def _finished_epochs(run_dir: Path) -> int:
    """已完成的 epoch 数：取 results.csv 最后一行的 epoch 列（续训后行数不等于 epoch 数）。"""
    csv_path = run_dir / "results.csv"
    if not csv_path.is_file():
        return 0
    with csv_path.open("r", encoding="utf-8", errors="replace") as fh:
        rows = [ln.strip() for ln in fh.read().splitlines() if ln.strip()]
    for line in reversed(rows[1:]):
        try:
            return int(float(line.split(",")[0]))
        except (ValueError, IndexError):
            continue
    return 0


def run_one(split: str, seed: int, model: str, epochs: int, imgsz: int,
            batch: int, workers: int, patience: int, resume: bool = True,
            min_free_gb: float = 2.5, tag: str = "") -> int:
    name = f"{split}_s{seed}" + (f"_{tag}" if tag else "")
    data = ROOT / "research_out" / "open_set_figshare" / split / "data_known.yaml"
    if not data.is_file():
        log(f"[跳过] {name}: 缺少 {data}")
        return 2
    project = ROOT / "research_out" / "runs_figshare"
    run_dir = project / name
    last_pt = run_dir / "weights" / "last.pt"
    model_arg = model
    extra: list[str] = []
    # 只要存在 last.pt 就续训：全新 run 不会有 last.pt，因此该判据不会误伤
    if resume and last_pt.is_file() and _finished_epochs(run_dir) < epochs:
        model_arg = str(last_pt)
        extra = ["--resume"]
        log(f"[续训] {name}: 从 {last_pt.name} 恢复（csv 已完成 {_finished_epochs(run_dir)} epoch）")
    cmd = [
        sys.executable, str(ROOT / "training" / "research" / "train_external.py"),
        "--data", str(data),
        "--model", model_arg,
        "--epochs", str(epochs),
        "--imgsz", str(imgsz),
        "--batch", str(batch),
        "--workers", str(workers),
        "--patience", str(patience),
        "--seed", str(seed),
        "--project", str(project),
        "--name", name,
        *extra,
    ]
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{name}.log"
    wait_memory(min_free_gb)
    log(f"[开始] {name} -> {log_path}")
    env = dict(os.environ, PYTHONIOENCODING="utf-8", KMP_DUPLICATE_LIB_OK="TRUE")
    with log_path.open("a", encoding="utf-8", errors="replace") as fh:
        fh.write(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} start {name} =====\n")
        fh.flush()
        proc = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=env)
    log(f"[结束] {name} exit={proc.returncode}")
    return proc.returncode


def run_eval(split: str, seed: int, tag: str = "") -> int:
    """训练结束后立刻做开放集评估，产物写入 research_out/eval_figshare/<name>/。"""
    name = f"{split}_s{seed}" + (f"_{tag}" if tag else "")
    model = ROOT / "research_out" / "runs_figshare" / name / "weights" / "best.pt"
    split_dir = ROOT / "research_out" / "open_set_figshare" / split
    out_dir = ROOT / "research_out" / "eval_figshare" / name
    if (out_dir / "metrics.json").is_file():
        log(f"[跳过评估] {name}: 已存在 metrics.json")
        return 0
    if not model.is_file():
        log(f"[跳过评估] {name}: 缺少 {model}")
        return 2
    cmd = [
        sys.executable, str(ROOT / "training" / "research" / "open_set_eval.py"),
        "--model", str(model), "--split-dir", str(split_dir), "--out", str(out_dir),
    ]
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"eval_{name}.log"
    log(f"[评估] {name} -> {log_path}")
    env = dict(os.environ, PYTHONIOENCODING="utf-8", KMP_DUPLICATE_LIB_OK="TRUE")
    with log_path.open("a", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=env)
    log(f"[评估结束] {name} exit={proc.returncode}")
    return proc.returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="顺序训练队列")
    parser.add_argument("--wait-pid", type=int, default=0, help="先等待该 PID 结束")
    parser.add_argument("--runs", required=True, help="形如 S5:42,S1:43,S5:43")
    parser.add_argument("--model", default="yolov8s.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--retries", type=int, default=1,
                        help="单个 run 失败后的重试次数（重试时尝试从 last.pt 续训）")
    parser.add_argument("--min-free-gb", type=float, default=2.5,
                        help="启动每个 run 前要求的最小可用提交内存（GB），不足则等待")
    parser.add_argument("--eval", action="store_true",
                        help="每个 run 训练完成后立刻做开放集评估")
    parser.add_argument("--tag", default="",
                        help="run 名后缀（如 n / m / rerun），用于模型家族对比与重跑，避免覆盖已有目录")
    args = parser.parse_args(argv)
    tag = (args.tag or "").strip()

    runs: list[tuple[str, int]] = []
    for item in args.runs.split(","):
        item = item.strip()
        if not item:
            continue
        split, _, seed = item.partition(":")
        runs.append((split.strip().upper(), int(seed or 42)))

    log(f"队列共 {len(runs)} 个 run: {runs}")
    if args.wait_pid:
        wait_pid(args.wait_pid)

    failed: list[str] = []
    for split, seed in runs:
        name = f"{split}_s{seed}" + (f"_{tag}" if tag else "")
        run_dir = ROOT / "research_out" / "runs_figshare" / name
        done = _finished_epochs(run_dir)
        if done >= args.epochs:
            log(f"[跳过] {name}: 已完成 {done} epoch")
            continue
        code = 1
        for attempt in range(args.retries + 1):
            if attempt:
                log(f"[重试 {attempt}/{args.retries}] {name}")
            code = run_one(split, seed, args.model, args.epochs, args.imgsz,
                           args.batch, args.workers, args.patience,
                           resume=True, min_free_gb=args.min_free_gb, tag=tag)
            if code == 0 or _finished_epochs(run_dir) >= args.epochs:
                code = 0
                break
        if code != 0:
            failed.append(f"{name}(exit={code}, epoch={_finished_epochs(run_dir)})")
        elif args.eval:
            if run_eval(split, seed, tag=tag) != 0:
                failed.append(f"{name}(eval失败)")

    log(f"队列完成，失败: {failed if failed else '无'}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())

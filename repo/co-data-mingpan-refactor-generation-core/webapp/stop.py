"""LotteryGPT Console 端口清理脚本。

用法：
    python -m webapp.stop          # 清理 8765 端口 + webapp.run / webapp.worker 残留
    python -m webapp.stop --port 9000

由 stop.bat 调用，也可命令行直接运行。Windows / Linux / macOS 通用。
"""
from __future__ import annotations

import argparse
import io
import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Set

from webapp.config import DEFAULT_PORT, SERVER_PID, WORKER_PID, ensure_runtime_dirs


def _pids_on_port(port: int) -> Set[int]:
    pids: Set[int] = set()
    if os.name == "nt":
        out = subprocess.run(
            ["netstat", "-ano"], capture_output=True, text=True, encoding="gbk", errors="ignore"
        ).stdout
        for line in out.splitlines():
            if f":{port} " in line and "LISTENING" in line.upper():
                parts = line.split()
                if parts and parts[-1].isdigit():
                    pids.add(int(parts[-1]))
    else:
        try:
            out = subprocess.run(
                ["lsof", "-iTCP", f":{port}", "-sTCP:LISTEN", "-t"],
                capture_output=True, text=True,
            ).stdout
            for line in out.splitlines():
                if line.strip().isdigit():
                    pids.add(int(line.strip()))
        except FileNotFoundError:
            pass
    return pids


def _pids_by_cmdline_match(keywords: List[str]) -> Set[int]:
    pids: Set[int] = set()
    if os.name == "nt":
        try:
            out = subprocess.run(
                ["wmic", "process", "get", "ProcessId,CommandLine", "/format:csv"],
                capture_output=True, text=True, encoding="gbk", errors="ignore",
            ).stdout
        except FileNotFoundError:
            return pids
        for line in out.splitlines():
            line = line.strip()
            if not line or line.startswith("Node"):
                continue
            lower = line.lower()
            if "python" not in lower:
                continue
            for kw in keywords:
                if kw.lower() in lower:
                    # csv: Node,CommandLine,ProcessId
                    parts = line.rsplit(",", 1)
                    if len(parts) == 2 and parts[1].isdigit():
                        pids.add(int(parts[1]))
                    break
    else:
        try:
            out = subprocess.run(["ps", "-eo", "pid,cmd"], capture_output=True, text=True).stdout
        except FileNotFoundError:
            return pids
        for line in out.splitlines()[1:]:
            lower = line.lower()
            if "python" not in lower:
                continue
            for kw in keywords:
                if kw.lower() in lower:
                    head = line.strip().split(None, 1)
                    if head and head[0].isdigit():
                        pids.add(int(head[0]))
                    break
    return pids


def _kill(pid: int) -> bool:
    try:
        if os.name == "nt":
            r = subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                capture_output=True, text=True, encoding="gbk", errors="ignore",
            )
            return r.returncode == 0 or pid not in _process_table()
        os.kill(pid, signal.SIGKILL)
        return True
    except (ProcessLookupError, PermissionError):
        return False
    except Exception:  # noqa: BLE001
        return False


def _setup_stdout_for_console() -> None:
    """Windows cmd 默认 GBK；Python ≥3.8 在 cmd 下 stdout 也是 GBK，不用动。
    在 PowerShell 7+ 或 Windows Terminal 已是 UTF-8。
    Linux/macOS 用 UTF-8。所以默认就好，只在 stdout 真的不能 encode 中文时回退。"""
    if os.name != "nt":
        return
    enc = (getattr(sys.stdout, "encoding", "") or "").lower()
    # 只在明确报错的情况下回退 GBK
    if enc in {"ascii", ""}:
        try:
            sys.stdout = io.TextIOWrapper(
                sys.stdout.buffer, encoding="gbk", errors="replace", line_buffering=True
            )
            sys.stderr = io.TextIOWrapper(
                sys.stderr.buffer, encoding="gbk", errors="replace", line_buffering=True
            )
        except (AttributeError, ValueError):
            pass


def _pid_file_pids(paths: Iterable[Path]) -> Dict[int, Path]:
    pids: Dict[int, Path] = {}
    for path in paths:
        try:
            text = path.read_text(encoding="ascii").strip()
        except FileNotFoundError:
            continue
        if text.isdigit():
            pids[int(text)] = path
    return pids


def _process_table() -> Dict[int, int]:
    table: Dict[int, int] = {}
    if os.name == "nt":
        try:
            out = subprocess.run(
                ["wmic", "process", "get", "ProcessId,ParentProcessId", "/format:csv"],
                capture_output=True, text=True, encoding="gbk", errors="ignore",
            ).stdout
        except FileNotFoundError:
            return table
        for line in out.splitlines():
            parts = [part.strip() for part in line.split(",") if part.strip()]
            if len(parts) >= 3 and parts[-1].isdigit() and parts[-2].isdigit():
                table[int(parts[-1])] = int(parts[-2])
        return table
    try:
        out = subprocess.run(["ps", "-eo", "pid,ppid"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return table
    for line in out.splitlines()[1:]:
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            table[int(parts[0])] = int(parts[1])
    return table


def _protected_pids() -> Set[int]:
    table = _process_table()
    protected = {os.getpid()}
    pid = os.getpid()
    while pid in table:
        pid = table[pid]
        if pid <= 0 or pid in protected:
            break
        protected.add(pid)
    return protected


def _remove_pid_files(paths: Iterable[Path], killed: Set[int], protected: Set[int]) -> None:
    live_pids = set(_process_table())
    for pid, path in _pid_file_pids(paths).items():
        if pid in protected:
            continue
        if pid in killed or pid not in live_pids:
            try:
                path.unlink()
            except FileNotFoundError:
                pass


def main(argv: List[str] | None = None) -> int:
    _setup_stdout_for_console()
    ensure_runtime_dirs()
    p = argparse.ArgumentParser(description="清理 LotteryGPT Console 残留进程")
    p.add_argument("--port", type=int, default=DEFAULT_PORT, help="占用端口（默认 8765）")
    p.add_argument("--quiet", action="store_true", help="不打印未发现进程的信息")
    args = p.parse_args(argv)

    protected = _protected_pids()
    pid_file_pids = _pid_file_pids([SERVER_PID, WORKER_PID])
    port_pids = {pid for pid in _pids_on_port(args.port) if pid not in protected}
    leftover = {
        pid for pid in _pids_by_cmdline_match(["-m webapp.run", "-m webapp.worker"])
        if pid not in protected
    }
    file_pids = {pid for pid in pid_file_pids if pid not in protected}
    all_targets = port_pids | leftover | file_pids

    killed: Set[int] = set()
    for pid in sorted(all_targets):
        tag = []
        if pid in file_pids:
            tag.append(f"PID 文件 {pid_file_pids[pid].name}")
        if pid in port_pids:
            tag.append(f"占用端口 {args.port}")
        if pid in leftover:
            tag.append("webapp 残留")
        print(f"  · PID {pid} ({' / '.join(tag)}) → 结束")
        if _kill(pid):
            killed.add(pid)
    _remove_pid_files([SERVER_PID, WORKER_PID], killed, protected)

    if killed:
        print(f"[OK] 已清理 {len(killed)} 个进程，端口 {args.port} 已释放。")
    elif not args.quiet:
        print(f"[INFO] 没有需要清理的进程（端口 {args.port} 已空闲）。")
    return 0


if __name__ == "__main__":
    sys.exit(main())

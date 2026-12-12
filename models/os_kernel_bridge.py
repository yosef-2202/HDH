# -*- coding: utf-8 -*-
"""
Module cầu nối cơ chế Hệ điều hành (OS Kernel Bridge) cho đồ án môn Hệ điều hành.

Cài đặt các cơ chế HĐH chuẩn mực, chạy xuyên nền tảng (Windows/macOS PC & Linux Server):
1. Readers-Writers Lock (RWLock - ưu tiên chống bỏ đói Writer) cho bộ đệm cấu hình trên RAM.
2. Counting Semaphore (BoundedSemaphore) kiểm soát hạn mức tác vụ AI/OpenCV nặng toàn cục.
3. Signal Handling (SIGINT, SIGTERM) & Graceful Shutdown thu hồi tài nguyên an toàn.
4. OS Watchdog Daemon (Event.wait không Busy Waiting): chủ động thu hồi phiên quá hạn
   và bảo vệ áp lực bộ nhớ (Memory Pressure Guard + GC).
5. Trích xuất thông số tầng nhân HĐH thời gian thực: Context Switches, File Descriptors/Handles,
   CPU Affinity, cgroups v1/v2, phát hiện RAM Disk (tmpfs), và cơ chế tạo tiến trình (fork CoW vs spawn).
"""
from __future__ import annotations

import atexit
import gc
import multiprocessing
import os
import platform
import signal
import sys
import threading
import time
from contextlib import contextmanager
from typing import Callable, Optional

import psutil
from flask import Blueprint, jsonify

os_bridge_bp = Blueprint('os_bridge_bp', __name__)

_current_process = psutil.Process(os.getpid())
_boot_monotonic = time.monotonic()


# ==============================================================================
# 1. READERS-WRITERS LOCK (Bài toán Đọc/Ghi kinh điển - chống Writer Starvation)
# ==============================================================================
class ReadWriteLock:
    """
    Khóa Đọc/Ghi (RWLock) cài đặt bằng Monitor (threading.Condition):
    - Cho phép nhiều luồng đọc song song (Concurrent Readers) với độ phức tạp O(1).
    - Đảm bảo độc quyền khi ghi (Exclusive Writer).
    - Theo dõi số Writer đang chờ (_waiting_writers) để chặn Reader mới chen ngang,
      tránh hiện tượng bỏ đói tiến trình ghi (Writer Starvation).
    """

    def __init__(self):
        self._cond = threading.Condition(threading.Lock())
        self._readers = 0
        self._writer_active = False
        self._waiting_writers = 0
        self._total_reads = 0
        self._total_writes = 0

    @contextmanager
    def read_lock(self):
        with self._cond:
            while self._writer_active or self._waiting_writers > 0:
                self._cond.wait()
            self._readers += 1
            self._total_reads += 1
        try:
            yield
        finally:
            with self._cond:
                self._readers -= 1
                if self._readers == 0:
                    self._cond.notify_all()

    @contextmanager
    def write_lock(self):
        with self._cond:
            self._waiting_writers += 1
            try:
                while self._writer_active or self._readers > 0:
                    self._cond.wait()
                self._writer_active = True
                self._total_writes += 1
            finally:
                self._waiting_writers -= 1
        try:
            yield
        finally:
            with self._cond:
                self._writer_active = False
                self._cond.notify_all()

    def get_stats(self) -> dict:
        with self._cond:
            return {
                "active_readers": self._readers,
                "writer_active": self._writer_active,
                "waiting_writers": self._waiting_writers,
                "total_reads": self._total_reads,
                "total_writes": self._total_writes,
            }


# ==============================================================================
# 2. COUNTING SEMAPHORE (Kiểm soát đồng thời tác vụ AI / Computer Vision nặng)
# ==============================================================================
class HeavyTaskSemaphore:
    """
    Bao bọc threading.BoundedSemaphore để giới hạn tổng số tác vụ nặng (AI Vision / OpenCV)
    chạy đồng thời trên toàn hệ thống, tránh bão hòa CPU/RAM (Thrashing) khi 5 module cùng tải cao.
    """

    def __init__(self, max_permits: int = 8):
        self.max_permits = max(1, int(max_permits))
        self._sem = threading.BoundedSemaphore(self.max_permits)
        self._stat_lock = threading.Lock()
        self._in_use = 0
        self._peak_in_use = 0
        self._acquired_total = 0
        self._timed_out_total = 0

    @contextmanager
    def acquire_slot(self, timeout: float = 15.0):
        acquired = self._sem.acquire(timeout=timeout)
        if not acquired:
            with self._stat_lock:
                self._timed_out_total += 1
            yield False
            return

        with self._stat_lock:
            self._in_use += 1
            self._acquired_total += 1
            if self._in_use > self._peak_in_use:
                self._peak_in_use = self._in_use
        try:
            yield True
        finally:
            with self._stat_lock:
                self._in_use = max(0, self._in_use - 1)
            self._sem.release()

    def get_stats(self) -> dict:
        with self._stat_lock:
            return {
                "max_permits": self.max_permits,
                "in_use": self._in_use,
                "available": max(0, self.max_permits - self._in_use),
                "peak_in_use": self._peak_in_use,
                "acquired_total": self._acquired_total,
                "timed_out_total": self._timed_out_total,
            }


# Khởi tạo thực thể toàn cục chia sẻ giữa các phân hệ
settings_rwlock = ReadWriteLock()
heavy_ai_semaphore = HeavyTaskSemaphore(
    max_permits=int(os.environ.get('HDH_MAX_HEAVY_AI_TASKS', 8) or 8)
)

# ==============================================================================
# 3. SIGNAL HANDLING & GRACEFUL SHUTDOWN (SIGINT / SIGTERM)
# ==============================================================================
shutdown_event = threading.Event()
_shutdown_lock = threading.Lock()
_shutdown_callbacks: list[tuple[str, Callable[[], None]]] = []
_shutdown_executed = False
_signals_registered = False


def register_shutdown_hook(name: str, callback: Callable[[], None]):
    """Đăng ký hàm dọn tài nguyên (đóng camera, checkpoint SQLite WAL, dừng worker) khi tắt tiến trình."""
    with _shutdown_lock:
        if not any(n == name for n, _ in _shutdown_callbacks):
            _shutdown_callbacks.append((name, callback))


def trigger_graceful_shutdown(reason: str = "atexit"):
    global _shutdown_executed
    with _shutdown_lock:
        if _shutdown_executed:
            return
        _shutdown_executed = True
        callbacks = list(_shutdown_callbacks)

    shutdown_event.set()
    for name, cb in callbacks:
        try:
            cb()
        except Exception as exc:
            print(f"[OS Graceful Shutdown] Lỗi khi dọn '{name}' ({reason}): {exc}")


def install_os_signal_handlers():
    """Đăng ký xử lý tín hiệu SIGINT (Ctrl+C) và SIGTERM (Container stop)."""
    global _signals_registered
    if _signals_registered:
        return
    _signals_registered = True

    def _handle_signal(signum, frame):
        try:
            sig_name = signal.Signals(signum).name
        except ValueError:
            sig_name = str(signum)
        print(f"\n[OS Signal] Nhận tín hiệu {sig_name} — Bắt đầu thu hồi tài nguyên an toàn...")
        trigger_graceful_shutdown(reason=sig_name)
        raise SystemExit(0)

    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, _handle_signal)
            except (ValueError, OSError, AttributeError):
                pass
    atexit.register(trigger_graceful_shutdown, "atexit")


# ==============================================================================
# 4. OS WATCHDOG DAEMON (Chủ động thu hồi phiên quá hạn & Memory Pressure Guard)
# ==============================================================================
_watchdog_started = False
_watchdog_lock = threading.Lock()
_watchdog_stats = {
    "sweeps": 0,
    "expired_sessions_reclaimed": 0,
    "gc_runs": 0,
    "last_sweep_ts": 0.0,
    "last_rss_mb": 0.0,
    "memory_pressure_events": 0,
}

# Ngưỡng cảnh báo áp lực bộ nhớ RSS cục bộ (mặc định 1200 MB hoặc 78% giới hạn Container)
LOCAL_RSS_GC_THRESHOLD_MB = float(os.environ.get('HDH_RSS_GC_MB', 1200) or 1200)


def _detect_cgroup_info() -> dict:
    if os.path.exists('/sys/fs/cgroup/memory.current') and os.path.exists('/sys/fs/cgroup/cpu.stat'):
        return {"available": True, "version": "v2", "source": "/sys/fs/cgroup/"}
    if os.path.exists('/sys/fs/cgroup/memory/memory.usage_in_bytes'):
        return {"available": True, "version": "v1", "source": "/sys/fs/cgroup/memory/"}
    return {"available": False, "version": "none", "source": "psutil_fallback"}


def _detect_temp_filesystem(temp_path: str) -> dict:
    """Kiểm tra thư mục static/temp đang nằm trên RAM Disk (tmpfs) hay ổ đĩa vật lý."""
    abs_path = os.path.abspath(temp_path)
    fs_type = "unknown"
    mount_point = ""
    try:
        # Trên Linux đọc /proc/mounts để phát hiện chuẩn xác tmpfs/overlay/ext4
        if os.path.isfile('/proc/mounts'):
            best_len = -1
            with open('/proc/mounts', 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 3:
                        mnt, fst = parts[1], parts[2]
                        if abs_path.startswith(mnt) and len(mnt) > best_len:
                            best_len = len(mnt)
                            mount_point = mnt
                            fs_type = fst
        else:
            best_len = -1
            norm_abs = os.path.normcase(abs_path)
            for part in psutil.disk_partitions(all=True):
                norm_mnt = os.path.normcase(part.mountpoint)
                if norm_abs.startswith(norm_mnt) and len(norm_mnt) > best_len:
                    best_len = len(norm_mnt)
                    mount_point = part.mountpoint
                    fs_type = part.fstype or "unknown"
    except Exception:
        pass
    is_ramdisk = fs_type.lower() in ('tmpfs', 'ramfs')
    return {
        "path": abs_path,
        "mount_point": mount_point,
        "fstype": fs_type,
        "is_ramdisk": is_ramdisk,
    }


def _watchdog_loop(interval_sec: float = 15.0):
    """
    Luồng nền OS Watchdog dùng shutdown_event.wait(interval) (trạng thái ngủ, 0% CPU Busy Waiting):
    - Chủ động quét & thu hồi các phiên hết hạn lease_timeout trong MODULE_LIMITERS.
    - Theo dõi áp lực bộ nhớ RSS và tự động chạy gc.collect() + dọn trạng thái video cũ khi cần.
    """
    while not shutdown_event.wait(timeout=interval_sec):
        reclaimed = 0
        try:
            from models.session_limiter import MODULE_LIMITERS
            for limiter in MODULE_LIMITERS.values():
                if hasattr(limiter, 'sweep_expired'):
                    reclaimed += limiter.sweep_expired()
        except Exception:
            pass

        rss_mb = 0.0
        gc_triggered = False
        try:
            rss_mb = round(_current_process.memory_info().rss / (1024 * 1024), 1)
            high_pressure = rss_mb >= LOCAL_RSS_GC_THRESHOLD_MB
            if not high_pressure:
                # Kiểm tra thêm ngưỡng % RAM trên Container Linux
                try:
                    from app import get_container_ram_info
                    ram_pct, _, _ = get_container_ram_info()
                    if ram_pct >= 80.0:
                        high_pressure = True
                except Exception:
                    pass

            if high_pressure:
                gc.collect()
                gc_triggered = True
                try:
                    from models.video import _sse_lock, _cleanup_stale_jobs_unlocked
                    with _sse_lock:
                        _cleanup_stale_jobs_unlocked(max_age_sec=300.0)
                except Exception:
                    pass
        except Exception:
            pass

        with _watchdog_lock:
            _watchdog_stats["sweeps"] += 1
            _watchdog_stats["expired_sessions_reclaimed"] += reclaimed
            _watchdog_stats["last_sweep_ts"] = time.time()
            _watchdog_stats["last_rss_mb"] = rss_mb
            if gc_triggered:
                _watchdog_stats["gc_runs"] += 1
                _watchdog_stats["memory_pressure_events"] += 1


def start_os_watchdog(interval_sec: float = 15.0):
    global _watchdog_started
    with _watchdog_lock:
        if _watchdog_started:
            return
        _watchdog_started = True
    t = threading.Thread(
        target=_watchdog_loop,
        args=(interval_sec,),
        name="OS-Watchdog",
        daemon=True,
    )
    t.start()


# ==============================================================================
# 5. CHẨN ĐOÁN TẦNG NHÂN HỆ ĐIỀU HÀNH (OS KERNEL DIAGNOSTICS)
# ==============================================================================
def collect_os_diagnostics(compact: bool = False) -> dict:
    """Thu thập toàn bộ thông số cấp Hệ điều hành của tiến trình đang chạy."""
    cgroup_info = _detect_cgroup_info()
    is_linux = platform.system().lower() == 'linux'
    env_mode = "Linux Server Container" if (is_linux and cgroup_info["available"]) else (
        "Linux Server/Host" if is_linux else f"Local PC ({platform.system()})"
    )

    try:
        ctx = _current_process.num_ctx_switches()
        ctx_voluntary = getattr(ctx, 'voluntary', 0)
        ctx_involuntary = getattr(ctx, 'involuntary', 0)
    except Exception:
        ctx_voluntary, ctx_involuntary = 0, 0

    try:
        open_handles = _current_process.num_fds() if hasattr(_current_process, 'num_fds') else _current_process.num_handles()
        handle_label = "file_descriptors" if hasattr(_current_process, 'num_fds') else "win32_handles"
    except Exception:
        open_handles, handle_label = 0, "handles"

    try:
        cpu_t = _current_process.cpu_times()
        user_cpu_s = round(cpu_t.user, 2)
        kernel_cpu_s = round(cpu_t.system, 2)
    except Exception:
        user_cpu_s, kernel_cpu_s = 0.0, 0.0

    try:
        mem_info = _current_process.memory_info()
        rss_mb = round(mem_info.rss / (1024 * 1024), 1)
        vms_mb = round(mem_info.vms / (1024 * 1024), 1)
    except Exception:
        rss_mb, vms_mb = 0.0, 0.0

    try:
        affinity = list(_current_process.cpu_affinity()) if hasattr(_current_process, 'cpu_affinity') else []
    except Exception:
        affinity = []

    try:
        start_methods = multiprocessing.get_all_start_methods()
        default_mp_method = multiprocessing.get_start_method(allow_none=True) or (start_methods[0] if start_methods else "spawn")
    except Exception:
        start_methods, default_mp_method = ["spawn"], "spawn"

    with _watchdog_lock:
        wd_snapshot = dict(_watchdog_stats)

    if compact:
        return {
            "environment_mode": env_mode,
            "cgroup_version": cgroup_info["version"],
            "active_threads": threading.active_count(),
            "open_handles": open_handles,
            "ctx_switches_voluntary": ctx_voluntary,
            "ctx_switches_involuntary": ctx_involuntary,
            "process_rss_mb": rss_mb,
            "ai_semaphore": heavy_ai_semaphore.get_stats(),
            "rwlock_reads": settings_rwlock.get_stats()["total_reads"],
            "rwlock_writes": settings_rwlock.get_stats()["total_writes"],
            "watchdog_sweeps": wd_snapshot["sweeps"],
        }

    from models.session_limiter import TEMP_FOLDER, MODULE_LIMITERS, _protected_files_lock, _protected_files
    with _protected_files_lock:
        protected_count = len(_protected_files)

    thread_names = [t.name for t in threading.enumerate()]
    temp_fs = _detect_temp_filesystem(TEMP_FOLDER)

    return {
        "success": True,
        "environment": {
            "mode": env_mode,
            "os": platform.system(),
            "release": platform.release(),
            "python_version": sys.version.split()[0],
            "pid": os.getpid(),
            "uptime_sec": round(time.monotonic() - _boot_monotonic, 1),
            "cgroups": cgroup_info,
            "multiprocessing_default": default_mp_method,
            "supports_fork_cow": "fork" in start_methods,
        },
        "scheduler_and_cpu": {
            "logical_cores": psutil.cpu_count(logical=True) or 1,
            "physical_cores": psutil.cpu_count(logical=False) or 1,
            "cpu_affinity": affinity,
            "user_cpu_seconds": user_cpu_s,
            "kernel_cpu_seconds": kernel_cpu_s,
            "context_switches": {
                "voluntary": ctx_voluntary,
                "involuntary": ctx_involuntary,
            },
            "active_threads_count": len(thread_names),
            "active_threads": thread_names,
        },
        "memory_and_storage": {
            "process_rss_mb": rss_mb,
            "process_vms_mb": vms_mb,
            "open_io_count": open_handles,
            "open_io_type": handle_label,
            "protected_temp_files": protected_count,
            "temp_filesystem": temp_fs,
            "storage_backend": "SQLite (WAL Mode, Local)",
        },
        "synchronization_primitives": {
            "settings_rwlock": settings_rwlock.get_stats(),
            "heavy_ai_semaphore": heavy_ai_semaphore.get_stats(),
            "module_monitors": {k: v.get_status() for k, v in MODULE_LIMITERS.items()},
        },
        "watchdog_daemon": wd_snapshot,
    }


@os_bridge_bp.route('/api/os/diagnostics', methods=['GET'])
def api_os_diagnostics():
    """Endpoint chẩn đoán trực tiếp các cơ chế Hệ điều hành đang vận hành trong tiến trình."""
    return jsonify(collect_os_diagnostics(compact=False))

"""Background indexing job manager with live progress and cancellation."""

from __future__ import annotations

import logging
import secrets
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .db import utc_now_iso
from .service import MicroSearchService

log = logging.getLogger(__name__)


@dataclass
class IndexJob:
    id: str
    label: str
    targets: list[dict[str, str]]
    force: bool = False
    use_ocr: bool = True
    max_files_per_folder: int = 50000
    status: str = "queued"  # queued | running | completed | failed | cancelled
    total_files: int = 0
    processed: int = 0
    indexed: int = 0
    skipped: int = 0
    removed: int = 0
    errors_count: int = 0
    current_folder: str = ""
    current_file: str = ""
    error_message: str | None = None
    created_at: str = field(default_factory=utc_now_iso)
    finished_at: str | None = None
    elapsed_ms: float = 0.0
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)

    def to_dict(self) -> dict[str, Any]:
        pct = 0.0
        if self.total_files > 0:
            pct = min(100.0, round((self.processed / self.total_files) * 100.0, 1))
        elif self.status == "completed":
            pct = 100.0
        return {
            "id": self.id,
            "label": self.label,
            "targets": self.targets,
            "status": self.status,
            "total_files": self.total_files,
            "processed": self.processed,
            "percent": pct,
            "indexed": self.indexed,
            "skipped": self.skipped,
            "removed": self.removed,
            "errors_count": self.errors_count,
            "current_folder": self.current_folder,
            "current_file": self.current_file,
            "error_message": self.error_message,
            "created_at": self.created_at,
            "finished_at": self.finished_at,
            "elapsed_ms": round(self.elapsed_ms, 1),
        }


def detect_pc_folders(home: Path | None = None) -> list[dict[str, Any]]:
    """Detect common personal folders on the local machine."""
    base = (home or Path.home()).resolve()
    candidates = [
        ("Desktop", base / "Desktop"),
        ("Documents", base / "Documents"),
        ("Pictures", base / "Pictures"),
        ("Downloads", base / "Downloads"),
        ("Projects", base / "Projects"),
    ]
    found: list[dict[str, Any]] = []
    for label, path in candidates:
        if path.exists() and path.is_dir():
            found.append({"label": label, "path": str(path)})
    return found


class IndexJobManager:
    """Runs multi-folder indexing jobs in background threads with live progress."""

    def __init__(self, service: MicroSearchService) -> None:
        self.service = service
        self._lock = threading.Lock()
        self._jobs: dict[str, IndexJob] = {}
        self._order: list[str] = []

    def start_job(
        self,
        *,
        targets: list[dict[str, str]],
        label: str,
        force: bool = False,
        use_ocr: bool = True,
        max_files_per_folder: int = 50000,
    ) -> dict[str, Any]:
        clean_targets: list[dict[str, str]] = []
        for t in targets:
            raw_path = str(t.get("path", "")).strip()
            if not raw_path:
                continue
            resolved = Path(raw_path).expanduser().resolve()
            if not resolved.exists() or not resolved.is_dir():
                raise FileNotFoundError(f"Directory does not exist: {resolved}")
            clean_targets.append(
                {
                    "path": str(resolved),
                    "label": str(t.get("label") or resolved.name or str(resolved)).strip(),
                }
            )

        if not clean_targets:
            raise ValueError("No valid folders provided to index.")

        job = IndexJob(
            id=secrets.token_hex(6),
            label=label,
            targets=clean_targets,
            force=force,
            use_ocr=use_ocr,
            max_files_per_folder=max_files_per_folder,
        )
        with self._lock:
            self._jobs[job.id] = job
            self._order.insert(0, job.id)
            # Keep last 25 jobs in memory
            for old_id in self._order[25:]:
                self._jobs.pop(old_id, None)
            self._order = self._order[:25]

        thread = threading.Thread(target=self._run_job, args=(job,), daemon=True)
        thread.start()
        return job.to_dict()

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self._jobs[jid].to_dict() for jid in self._order if jid in self._jobs]

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.to_dict() if job else None

    def cancel_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return None
            job.cancel_event.set()
            if job.status in ("queued", "running"):
                job.status = "cancelled"
                job.finished_at = utc_now_iso()
            return job.to_dict()

    def _run_job(self, job: IndexJob) -> None:
        t0 = time.perf_counter()
        with self._lock:
            if job.cancel_event.is_set():
                return
            job.status = "running"

        try:
            # Phase 1: fast pre-scan to count supported files across all target folders
            folder_files: list[tuple[dict[str, str], list[Path]]] = []
            total = 0
            for target in job.targets:
                if job.cancel_event.is_set():
                    break
                files = self.service.discover_supported_files(
                    target["path"],
                    max_files=job.max_files_per_folder,
                )
                folder_files.append((target, files))
                total += len(files)

            with self._lock:
                job.total_files = total

            # Phase 2: index incrementally with live progress updates
            for target, files in folder_files:
                if job.cancel_event.is_set():
                    break
                with self._lock:
                    job.current_folder = target["label"]

                def _on_progress(
                    fpath: Path,
                    status: str,
                    *,
                    _job: IndexJob = job,
                ) -> None:
                    with self._lock:
                        _job.processed += 1
                        _job.current_file = fpath.name
                        if status == "indexed":
                            _job.indexed += 1
                        elif status == "skipped":
                            _job.skipped += 1
                        elif status == "error":
                            _job.errors_count += 1
                        _job.elapsed_ms = (time.perf_counter() - t0) * 1000.0

                res = self.service.index_folder(
                    target["path"],
                    label=target["label"],
                    force=job.force,
                    use_ocr=job.use_ocr,
                    max_files=job.max_files_per_folder,
                    pre_discovered=files,
                    on_progress=_on_progress,
                    cancel_event=job.cancel_event,
                )
                with self._lock:
                    job.removed += int(res.get("removed", 0))
                    job.elapsed_ms = (time.perf_counter() - t0) * 1000.0

            with self._lock:
                job.elapsed_ms = (time.perf_counter() - t0) * 1000.0
                job.current_file = ""
                job.finished_at = utc_now_iso()
                if job.cancel_event.is_set():
                    job.status = "cancelled"
                else:
                    job.status = "completed"
        except Exception as exc:
            log.exception("Background index job %s failed", job.id)
            with self._lock:
                job.status = "failed"
                job.error_message = str(exc)
                job.finished_at = utc_now_iso()
                job.elapsed_ms = (time.perf_counter() - t0) * 1000.0

"""Load pipeline.toml and derive per-process configs from it."""

from __future__ import annotations

import json
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    root: Path
    staging: Path
    segments: Path
    run: Path

    @property
    def status_file(self) -> Path:
        return self.run / "status.json"

    @property
    def fetcher_config(self) -> Path:
        return self.run / "fetcher.json"


@dataclass(frozen=True)
class Process:
    name: str
    enabled: bool
    binary: Path
    args: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class PipelineConfig:
    source_path: Path
    paths: Paths
    fetcher: dict
    encoder: dict
    ui_port: int
    restart_backoff_max_s: float
    status_interval_s: float
    sources: list[dict]
    budget: dict = field(default_factory=dict)
    retention: dict = field(default_factory=dict)
    bench: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> PipelineConfig:
        path = Path(path).resolve()
        raw = tomllib.loads(path.read_text())
        root = path.parent
        p = raw.get("paths", {})
        paths = Paths(
            root=root,
            staging=root / p.get("staging", "data/staging"),
            segments=root / p.get("segments", "data/segments"),
            run=root / p.get("run", "data/run"),
        )
        sup = raw.get("supervisor", {})
        return cls(
            source_path=path,
            paths=paths,
            fetcher=raw.get("fetcher", {}),
            encoder=raw.get("encoder", {}),
            ui_port=int(raw.get("ui", {}).get("port", 8501)),
            restart_backoff_max_s=float(sup.get("restart_backoff_max_s", 30)),
            status_interval_s=float(sup.get("status_interval_s", 2)),
            sources=raw.get("sources", []),
            budget=raw.get("budget", {}),
            retention=raw.get("retention", {}),
            bench=raw.get("bench", {}),
        )

    # -- disk budget --

    @property
    def data_dir(self) -> Path:
        return self.paths.root / self.budget.get("data_dir", "data")

    @property
    def max_data_gb(self) -> float:
        return float(self.budget.get("max_gb", 20))

    @property
    def min_free_gb(self) -> float:
        return float(self.budget.get("min_free_gb", 10))

    def retention_args(self) -> list[str]:
        """Per-source segment budgets as encoder flags (same for Python and C++)."""
        args = ["--retention-gb", str(self.retention.get("default_gb", 2))]
        for name, gb in self.retention.get("sources", {}).items():
            args += ["--retention", f"{name}={gb}"]
        return args

    def ensure_dirs(self) -> None:
        for d in (self.paths.staging, self.paths.segments, self.paths.run):
            d.mkdir(parents=True, exist_ok=True)

    def write_fetcher_config(self, sources: list[dict] | None = None) -> Path:
        """Render the JSON config the Go fetcher reads (see fetcher_go/internal/config)."""
        f = self.fetcher
        doc = {
            "data_dir": str(self.data_dir),
            "min_free_gb": self.min_free_gb,
            "max_data_gb": self.max_data_gb,
            "staging_dir": str(self.paths.staging),
            "workers": f.get("workers", 4),
            "default_rate_per_sec": f.get("default_rate_per_sec", 2.0),
            "max_retries": f.get("max_retries", 5),
            "request_timeout": f.get("request_timeout", "5m"),
            "metrics_interval": f.get("metrics_interval", "15s"),
            "sources": self.sources if sources is None else sources,
        }
        if ua := f.get("user_agent"):
            doc["user_agent"] = ua
        out = self.paths.fetcher_config
        tmp = out.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(doc, indent=2))
        tmp.replace(out)
        return out

    def processes(self, *, once: bool = False, verbose: bool = False) -> list[Process]:
        r = self.paths.root
        fetch_args = ["-config", str(self.paths.fetcher_config)]
        if once:
            fetch_args.append("-once")
        if verbose:
            fetch_args.append("-v")
        enc = self.encoder
        if enc.get("impl", "python") == "python":
            encoder = Process(
                name="encoder",
                enabled=bool(enc.get("enabled", True)),
                binary=Path(sys.executable),
                args=[
                    "-m", "polyglot.pyencoder",
                    "--staging", str(self.paths.staging),
                    "--segments", str(self.paths.segments),
                    "--watch",
                    *self.retention_args(),
                ],
            )
        else:
            encoder = Process(
                name="encoder",
                enabled=bool(enc.get("enabled", True)),
                binary=r / enc.get("binary", "json_encoder_cpp/build/release/json_encoder_cli"),
                # The C++ CLI is expected to match polyglot.pyencoder's flags.
                args=[
                    "--staging", str(self.paths.staging),
                    "--segments", str(self.paths.segments),
                    "--watch",
                    *self.retention_args(),
                    *map(str, enc.get("args", [])),
                ],
            )
        return [
            Process(
                name="fetcher",
                enabled=bool(self.fetcher.get("enabled", True)),
                binary=r / self.fetcher.get("binary", "fetcher_go/bin/fetcher"),
                args=fetch_args,
            ),
            encoder,
        ]

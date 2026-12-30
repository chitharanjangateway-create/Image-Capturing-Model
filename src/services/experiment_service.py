"""Persistent experiment history registry backed by JSON (no mock entries)."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


class ExperimentRegistry:
    """Stores and retrieves real experiment runs from outputs/experiments.json."""

    def __init__(self, registry_path: Path, report_path: Optional[Path] = None) -> None:
        self.registry_path = registry_path
        self.report_path = report_path
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self._bootstrap_from_report()

    def _read(self) -> List[Dict[str, Any]]:
        if not self.registry_path.exists():
            return []
        try:
            data = json.loads(self.registry_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _write(self, items: List[Dict[str, Any]]) -> None:
        self.registry_path.write_text(json.dumps(items, indent=2), encoding="utf-8")

    def _bootstrap_from_report(self) -> None:
        """If registry is empty and a real comparison_report.json exists, register it once."""
        existing = self._read()
        if existing or self.report_path is None or not self.report_path.exists():
            return
        try:
            report = json.loads(self.report_path.read_text(encoding="utf-8"))
            info = report.get("experiment_info", {})
            bm = report.get("measured_test_metrics", {}).get("vinvl_baseline", {})
            hm = report.get("measured_test_metrics", {}).get("hybrid_vinvl_dinov2", {})
            deltas = report.get("measured_test_metrics", {}).get("improvement_delta", {})
            rel_pct = {}
            for k, d in deltas.items():
                bv = float(bm.get(k, 0.0))
                rel_pct[k] = round((float(d) / bv) * 100.0, 2) if bv > 0 else 0.0

            entry = {
                "experiment_id": "EXP-001",
                "timestamp_utc": datetime.fromtimestamp(
                    self.report_path.stat().st_mtime, tz=timezone.utc
                ).isoformat(),
                "model_version": f"Hybrid VinVL–DINOv2 ({info.get('fusion_type', 'adaptive_film_se')})",
                "baseline_model": "VinVL Baseline (Object Features Only)",
                "dataset_version": Path(str(info.get("dataset", "sample_dataset"))).parent.name,
                "dataset_scope": "Controlled Offline Compositional Benchmark (NOT COCO 5k)",
                "config": {
                    "seed": info.get("seed"),
                    "ce_epochs": info.get("ce_epochs"),
                    "scst_epochs": info.get("scst_epochs"),
                    "beam_size": info.get("beam_size"),
                    "device": info.get("device"),
                    "train_pairs": info.get("train_pairs"),
                    "val_images": info.get("val_images"),
                    "test_images": info.get("test_images"),
                    "baseline_params": info.get("baseline_params"),
                    "hybrid_params": info.get("hybrid_params"),
                },
                "checkpoints": {
                    "baseline": "outputs/checkpoints/vinvl_baseline.pt",
                    "hybrid": "outputs/checkpoints/hybrid_vinvl_dinov2.pt",
                },
                "metrics": {
                    "vinvl_baseline": bm,
                    "hybrid_vinvl_dinov2": hm,
                    "absolute_improvement": deltas,
                    "relative_improvement_pct": rel_pct,
                },
                "fusion_diagnostics": report.get("fusion_diagnostics", {}),
                "status": "completed",
            }
            self._write([entry])
        except Exception:
            pass

    def list_experiments(self) -> List[Dict[str, Any]]:
        return list(reversed(self._read()))

    def get_experiment(self, experiment_id: str) -> Optional[Dict[str, Any]]:
        for item in self._read():
            if item.get("experiment_id") == experiment_id:
                return item
        return None

    def record(self, entry: Dict[str, Any]) -> Dict[str, Any]:
        items = self._read()
        exp_id = entry.get("experiment_id") or f"EXP-{len(items) + 1:03d}"
        entry["experiment_id"] = exp_id
        entry.setdefault("timestamp_utc", datetime.now(timezone.utc).isoformat())
        items.append(entry)
        self._write(items)
        return entry

"""Camada L3: Trilha de auditoria append-only em JSONL e snapshots portáveis (Seção 9.4)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


class L3AuditLog:
    """Log append-only JSONL + exportação de snapshots portáveis."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.data_dir / "audit_log.jsonl"
        self.snapshots_dir = self.data_dir / "snapshots"
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)

    def append(self, event_type: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        record = {
            "ts": time.time(),
            "event_type": event_type,
            "payload": payload,
        }
        with self.log_path.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def read_recent(self, limit: int = 100, event_type: Optional[str] = None) -> List[Dict[str, Any]]:
        if not self.log_path.exists():
            return []
        lines = self.log_path.read_text(encoding="utf-8").splitlines()
        records: List[Dict[str, Any]] = []
        for raw in reversed(lines):
            if not raw.strip():
                continue
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if event_type and rec.get("event_type") != event_type:
                continue
            records.append(rec)
            if len(records) >= limit:
                break
        return records

    def export_snapshot(
        self,
        neurons: List[Dict[str, Any]],
        synapses: List[Dict[str, Any]],
        lineage: List[Dict[str, Any]],
    ) -> Path:
        ts_tag = time.strftime("%Y%m%d_%H%M%S")
        out_path = self.snapshots_dir / f"snapshot_{ts_tag}.json"
        payload = {
            "exported_at": time.time(),
            "neuron_count": len(neurons),
            "synapse_count": len(synapses),
            "lineage_count": len(lineage),
            "neurons": neurons,
            "synapses": synapses,
            "lineage": lineage,
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return out_path

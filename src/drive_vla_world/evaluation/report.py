"""Honest Markdown evidence report renderer."""
from __future__ import annotations
from typing import Any, Mapping

def build_report(results: Mapping[str, Any], *, environment: Mapping[str, Any], config_hash: str | None = None) -> str:
    lines=["# DriveVLA-World evaluation evidence", "", f"Environment: `{dict(environment)}`", f"Config hash: `{config_hash or 'unavailable'}`", ""]
    for key, label in (("synthetic","Synthetic"),("nuscenes_mini","nuScenes mini")):
        value=results.get(key); lines.extend([f"## {label}", ""])
        if not value: lines.extend(["Real-data acceptance incomplete; no metrics are reported.", ""]); continue
        lines.append(f"Samples: {value.get('sample_count','unavailable')}")
        lines.append(f"Checkpoint hash: `{value.get('checkpoint_hash', 'unavailable')}`")
        lines.append(f"Split hash: `{value.get('split_manifest_hash', 'unavailable')}`")
        for name, metric in value.get("metrics",{}).items(): lines.append(f"- {name}: {metric.get('value')} (source: {metric.get('source',key)}, denominator: {metric.get('validity_denominator','unavailable')})")
        lines.append("")
    lines.extend(["## Caveats", "", "Synthetic and nuScenes mini metrics are source-labelled and intentionally never combined."])
    return "\n".join(lines)+"\n"


def build_ablation_report(records: list[Mapping[str, Any]], *, environment: Mapping[str, Any]) -> str:
    """Render every requested ablation without inventing absent provenance."""
    lines = ["# DriveVLA-World ablation evidence", "", f"Environment: `{dict(environment)}`", ""]
    for record in records:
        lines.extend([f"## {record['name']}", "", f"- Source: `{record['source']}`", f"- Status: `{record['status']}`"])
        fields = (
            ("Config hash", "config_hash"),
            ("Checkpoint hash", "checkpoint_hash"),
            ("Split manifest hash", "split_manifest_hash"),
            ("Training steps", "training_steps"),
            ("Evaluated samples", "sample_count"),
        )
        for label, key in fields:
            if key in record:
                lines.append(f"- {label}: `{record[key]}`")
        if record.get("reason"):
            lines.append(f"- Reason: `{record['reason']}`")
        caveats = record.get("caveats", ())
        if caveats:
            lines.append(f"- Caveats: {'; '.join(str(value) for value in caveats)}")
        lines.append("")
    lines.extend(["## Shared caveats", "", "Each row is independently trained and evaluated; Synthetic and nuScenes mini evidence is never combined.", "Bounded runs are integration evidence, not benchmark-quality convergence results."])
    return "\n".join(lines) + "\n"

#!/usr/bin/env python3
"""
LLM-driven knowledge-graph extractor for software engineering project descriptions.

Inputs: free-form SE text (requirements, briefs, system descriptions).
Outputs: JSON KG with typed nodes/edges, optional GraphML/HTML visualization,
and optional direct load into Neo4j.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

from convergecode.utils.env import load_env_file


@dataclass
class Node:
    id: str
    label: str
    type: str
    attributes: dict[str, str]


@dataclass
class Edge:
    source: str
    target: str
    type: str
    strength: str  # "hard" or "soft"
    evidence: Optional[str] = None


class KGBuilder:
    def __init__(self) -> None:
        self.nodes: dict[str, Node] = {}
        self.edges: list[Edge] = []
        self._id_counter = 0

    def _new_id(self, prefix: str) -> str:
        self._id_counter += 1
        return f"{prefix}_{self._id_counter}"

    def add_node(
        self,
        label: str,
        ntype: str,
        attributes: Optional[dict[str, str]] = None,
        node_id: Optional[str] = None,
    ) -> str:
        key = f"{ntype}::{label.lower()}"
        for node in self.nodes.values():
            if f"{node.type}::{node.label.lower()}" == key:
                return node.id
        if node_id and node_id in self.nodes:
            return node_id
        node_id = node_id or self._new_id("N")
        self.nodes[node_id] = Node(id=node_id, label=label, type=ntype, attributes=attributes or {})
        return node_id

    def add_edge(
        self,
        source: str,
        target: str,
        etype: str,
        strength: str = "hard",
        evidence: Optional[str] = None,
    ) -> None:
        self.edges.append(Edge(source=source, target=target, type=etype, strength=strength, evidence=evidence))

    def to_dict(self) -> dict[str, object]:
        return {
            "nodes": [asdict(n) for n in self.nodes.values()],
            "edges": [asdict(e) for e in self.edges],
        }


def _slugify(text: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower())
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "node"


def _extract_json_payload(raw_text: str) -> dict[str, object]:
    raw_text = raw_text.strip()
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        start = raw_text.find("{")
        end = raw_text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("LLM response did not contain valid JSON.")
        return json.loads(raw_text[start : end + 1])


def _chat_completions(payload: dict[str, object], api_key: str, base_url: str) -> dict[str, object]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=data,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"LLM request failed: {exc.code} {exc.reason} - {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"LLM request failed: {exc}") from exc
    return json.loads(body)


def extract_clusters_with_llm(text: str, model: str, api_key: str, base_url: str) -> dict[str, object]:
    prompt = (
        "You are clustering a software engineering project description into four buckets. "
        "Return ONLY valid JSON with this schema:\n"
        "{\n"
        '  "structure": ["..."],\n'
        '  "requirements": ["..."],\n'
        '  "constraints_assumptions": ["..."],\n'
        '  "process_artifacts": ["..."]\n'
        "}\n\n"
        "Rules:\n"
        "- Keep entries short (phrases, not full sentences).\n"
        "- Structure = modules/subsystems + interfaces/flows.\n"
        "- Requirements = functional + non-functional.\n"
        "- Constraints/Assumptions = limits, rules, dependencies, implied constraints.\n"
        "- Process/Artifacts = files, build/run steps, tools, datasets, logs.\n"
        "- Do NOT invent content; ground all items in the text.\n\n"
        "Project description:\n"
        f"{text}\n"
    )
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": "Return JSON only."}, {"role": "user", "content": prompt}],
        "temperature": 0.3,
    }
    response = _chat_completions(payload, api_key, base_url)
    content = response["choices"][0]["message"]["content"]
    return _extract_json_payload(content)


def extract_kg_with_llm(text: str, clusters: dict[str, object], model: str, api_key: str, base_url: str) -> dict[str, object]:
    cluster_block = (
        "Step 1 Clusters:\n"
        f"Structure:\n- " + "\n- ".join(clusters.get("structure", [])) + "\n"
        f"Requirements:\n- " + "\n- ".join(clusters.get("requirements", [])) + "\n"
        f"Constraints/Assumptions:\n- " + "\n- ".join(clusters.get("constraints_assumptions", [])) + "\n"
        f"Process/Artifacts:\n- " + "\n- ".join(clusters.get("process_artifacts", [])) + "\n"
    )
    prompt = (
        "You are generating a very detailed knowledge graph based on the project description.\n"
        "Do NOT invent entities or relationships.\n\n"
        "Return ONLY valid JSON with this schema:\n"
        "{\n"
        '  "nodes": [\n'
        "    {\n"
        '      "id": "N1",\n'
        '      "label": "...",\n'
        '      "type": "Module|Requirement|Constraint|Artifact|System|Interface|Assumption|Other",\n'
        '      "attributes": {\n'
        '        "kind": "driver|constraint|assumption|functional|non-functional|structural|other",\n'
        '        "notes": "optional short clarification"\n'
        "      }\n"
        "    }\n"
        "  ],\n"
        '  "edges": [\n'
        "    {\n"
        '      "source": "N1",\n'
        '      "target": "N2",\n'
        '      "type": "implements|satisfies|constrains|communicates_with|depends_on|realized_by",\n'
        '      "strength": "hard|soft",\n'
        '      "evidence": "short quote or faithful paraphrase from the text"\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        "Rules:\n"
        "- Architecture-first: modules/subsystems and their connections are primary.\n"
        "- Use Module and Requirement as first-class node types.\n"
        "- Capture explicit entities directly stated in the text.\n"
        "- Capture implicit requirements or constraints ONLY when strongly implied.\n"
        "- strength=hard for structural, requirement, or constraint relations; soft for inferred or semantic relations.\n"
        "- Keep nodes coarse-grained; avoid low-level implementation details.\n"
        "- Do NOT add entities, attributes, or relationships not grounded in the description.\n\n"
        "Clustered architectural view:\n"
        f"{cluster_block}\n"
        "Project description:\n"
        f"{text}\n"
    )
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": "Return JSON only."}, {"role": "user", "content": prompt}],
        "temperature": 0.1,
    }
    response = _chat_completions(payload, api_key, base_url)
    content = response["choices"][0]["message"]["content"]
    return _extract_json_payload(content)


def build_kg(text: str) -> dict[str, object]:
    llm_model = os.getenv("LLM_MODEL", "gpt-5.2")
    llm_base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
    llm_api_key = os.getenv("OPENAI_API_KEY", "")
    if not llm_api_key:
        raise RuntimeError("OPENAI_API_KEY is required for LLM-based extraction.")

    clusters = extract_clusters_with_llm(text, llm_model, llm_api_key, llm_base_url)
    extracted = extract_kg_with_llm(text, clusters, llm_model, llm_api_key, llm_base_url)
    raw_nodes = extracted.get("nodes", [])
    raw_edges = extracted.get("edges", [])

    kg = KGBuilder()
    label_index: dict[str, str] = {}
    for node in raw_nodes:
        label = str(node.get("label", "")).strip()
        ntype = str(node.get("type", "Other")).strip() or "Other"
        if not label:
            continue
        node_id = node.get("id") or f"n_{_slugify(label)}"
        node_id = kg.add_node(label, ntype, node.get("attributes", {}), node_id=node_id)
        label_index[f"{label.lower()}::{ntype.lower()}"] = node_id

    for edge in raw_edges:
        source = str(edge.get("source", "")).strip()
        target = str(edge.get("target", "")).strip()
        etype = str(edge.get("type", "related_to")).strip() or "related_to"
        strength = str(edge.get("strength", "hard")).strip() or "hard"
        evidence = edge.get("evidence")

        if source not in kg.nodes and source:
            source = label_index.get(f"{source.lower()}::other", kg.add_node(source, "Other"))
        if target not in kg.nodes and target:
            target = label_index.get(f"{target.lower()}::other", kg.add_node(target, "Other"))
        if source in kg.nodes and target in kg.nodes:
            kg.add_edge(source, target, etype, strength, evidence)

    result = kg.to_dict()
    result["clusters"] = clusters
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract a high-level KG from a project description.")
    parser.add_argument("input_file", help="Path to the project description text file.")
    parser.add_argument("-o", "--output", default="kg_output.json", help="Output KG JSON path.")
    return parser.parse_args()


def main() -> None:
    load_env_file()
    args = parse_args()
    in_path = Path(args.input_file)
    if not in_path.exists():
        raise SystemExit(f"Input file not found: {in_path}")
    text = in_path.read_text(encoding="utf-8", errors="ignore")
    kg = build_kg(text)
    kg["metadata"] = {
        "source_file": str(in_path),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "schema_version": "0.1",
    }
    out_path = Path(args.output)
    out_path.write_text(json.dumps(kg, indent=2), encoding="utf-8")
    print(f"KG written to: {out_path}")


if __name__ == "__main__":
    main()


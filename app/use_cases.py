from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from app.config import ROOT_DIR

USE_CASE_DIR = ROOT_DIR / "config" / "use_cases"


def list_use_cases(include_stubs: bool = True) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for path in sorted(USE_CASE_DIR.glob("*.yaml")):
        with open(path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        if cfg.get("data_contract"):
            from app.data.mapping import validate_data_contract

            validate_data_contract(cfg["data_contract"])
        if not include_stubs and cfg.get("status") == "stub":
            continue
        cases.append(cfg)
    return cases


def load_use_case(use_case_id: str) -> dict[str, Any]:
    if not use_case_id or Path(use_case_id).name != use_case_id:
        raise ValueError("Invalid use case id.")
    path = USE_CASE_DIR / f"{use_case_id}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Use case config not found: {use_case_id}")
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg.get("data_contract"):
        from app.data.mapping import validate_data_contract

        validate_data_contract(cfg["data_contract"])
    return cfg


def load_prompt_template(use_case: dict[str, Any], workflow: str) -> str:
    prompt_path = (use_case.get("agent_prompts") or {}).get(workflow)
    if not prompt_path:
        raise ValueError(f"No prompt configured for workflow: {workflow}")

    path = (ROOT_DIR / prompt_path).resolve()
    prompts_root = (ROOT_DIR / "prompts").resolve()
    if not path.is_relative_to(prompts_root) or not path.is_file():
        raise ValueError(f"Invalid prompt template for workflow: {workflow}")
    return path.read_text(encoding="utf-8").strip()


def resolve_path(relative: str) -> Path:
    return ROOT_DIR / relative

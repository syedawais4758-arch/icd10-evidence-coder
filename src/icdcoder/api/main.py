from __future__ import annotations

import os
import time
from dataclasses import asdict

from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from ..ontology.guidelines import GuidelineEngine
from ..ontology.icd10cm import Ontology

ARTIFACT_DIR = os.getenv("ICD_ARTIFACT_DIR", "artifacts/coder")
RETRIEVER_DIR = os.getenv("ICD_RETRIEVER_DIR", "artifacts/retriever")

CODED = Counter("icd_codes_emitted_total", "Codes emitted after guidelines", ["code"])
SUPPRESSED = Counter("icd_codes_suppressed_total", "Codes suppressed by assertion status", ["status"])
RULES = Counter("icd_guideline_rewrites_total", "Guideline rewrites applied", ["rule"])
LATENCY = Histogram("icd_code_latency_seconds", "Coding latency")

app = FastAPI(title="ICD-10-CM Evidence Coder", version="1.0.0",
              description="Label-attention ICD-10-CM coding with evidence spans, assertion filtering, "
                          "guideline enforcement and conformal recall-controlled suggestions.")
_state: dict = {"ontology": Ontology.default()}
_state["engine"] = GuidelineEngine(_state["ontology"])


def get_coder():
    if "coder" not in _state:
        from ..inference.coder import ICDCoder

        try:
            _state["coder"] = ICDCoder(ARTIFACT_DIR)
        except FileNotFoundError as e:
            raise HTTPException(503, f"no trained coder at {ARTIFACT_DIR}; run `icd train`") from e
    return _state["coder"]


def get_retriever():
    if "retriever" not in _state:
        from ..models.retriever import CodeRetriever

        name = RETRIEVER_DIR if os.path.isdir(RETRIEVER_DIR) else os.getenv("ICD_RETRIEVER_BASE", "emilyalsentzer/Bio_ClinicalBERT")
        _state["retriever"] = CodeRetriever(name, _state["ontology"])
    return _state["retriever"]


class CodeRequest(BaseModel):
    text: str = Field(..., min_length=10)
    top_suggestions: int = Field(15, ge=1, le=100)


class GuidelineRequest(BaseModel):
    codes: list[str]


@app.get("/health")
def health():
    return {"status": "ok", "coder_loaded": "coder" in _state, "codes_in_ontology": len(_state["ontology"].codes)}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/v1/code")
def code(req: CodeRequest):
    t0 = time.perf_counter()
    res = get_coder().code(req.text, req.top_suggestions)
    for c in res.codes:
        CODED.labels(c["code"]).inc()
    for s in res.suppressed:
        SUPPRESSED.labels(s["assertion"]).inc()
    for a in res.guideline_actions:
        RULES.labels(a["rule"]).inc()
    LATENCY.observe(time.perf_counter() - t0)
    return asdict(res)


@app.post("/v1/guidelines/apply")
def guidelines(req: GuidelineRequest):
    """Audit any code set (human or model) against the implemented Official Guidelines rules."""
    unknown = [c for c in req.codes if c not in _state["ontology"]]
    if unknown:
        raise HTTPException(422, f"unknown codes: {unknown}")
    return asdict(_state["engine"].apply(req.codes))


@app.get("/v1/codes/{code}")
def code_info(code: str):
    ont = _state["ontology"]
    if code not in ont:
        raise HTTPException(404, "unknown code")
    c = ont[code]
    return {"code": c.code, "description": c.description, "billable": c.billable, "synonyms": list(c.synonyms),
            "ancestors": ont.ancestors(code), "children": ont.children(code),
            "billable_descendants": ont.most_specific_descendants(code)}


@app.get("/v1/search")
def search(q: str, k: int = 5):
    return [{"code": c, "description": _state["ontology"][c].description, "similarity": round(s, 4)}
            for c, s in get_retriever().search(q, k)]

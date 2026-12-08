"""Task runner for icdcoder: `nox -l` lists sessions, `nox -s tests` runs one.

nox (rather than make) because every task here is Python and sessions get their own
isolated virtualenvs, so the CI matrix and a laptop run the exact same commands.
"""
from __future__ import annotations

import nox

nox.options.sessions = ["lint", "tests"]
nox.options.reuse_existing_virtualenvs = True
PYTHONS = ["3.11", "3.12"]
TORCH_CPU = ["torch", "--index-url", "https://download.pytorch.org/whl/cpu"]


def _install(session: nox.Session, extras: str = "dev") -> None:
    session.install(*TORCH_CPU)
    session.install("-e", f".[{extras}]")


@nox.session
def lint(session: nox.Session) -> None:
    session.install("ruff")
    session.run("ruff", "check", "src", "tests")


@nox.session(python=PYTHONS)
def tests(session: nox.Session) -> None:
    """Fast suite: ontology, guidelines, assertion, conformal, API with a stub coder."""
    _install(session)
    session.run("pytest", "-q", "-m", "not model", "--cov=icdcoder", "--cov-report=term-missing", *session.posargs)


@nox.session(python="3.12")
def model_tests(session: nox.Session) -> None:
    """Trains bert-tiny coders end to end (downloads from the Hugging Face Hub)."""
    _install(session)
    session.run("pytest", "-q", "-m", "model", env={"RUN_MODEL_TESTS": "1"})


@nox.session(python="3.12", name="train")
def train(session: nox.Session) -> None:
    """Bio_ClinicalBERT label-attention coder. Extra args pass through: nox -s train -- --epochs 5"""
    _install(session, "dev,tracking")
    session.run("icd", "train", "--encoder", "emilyalsentzer/Bio_ClinicalBERT", *session.posargs)


@nox.session(python="3.12", name="train-fast")
def train_fast(session: nox.Session) -> None:
    _install(session)
    session.run("icd", "train", "--encoder", "prajjwal1/bert-small", "--epochs", "6", "--n-train", "1500", *session.posargs)


@nox.session(python="3.12", name="train-retriever")
def train_retriever(session: nox.Session) -> None:
    _install(session)
    session.run("icd", "train-retriever", *session.posargs)


@nox.session(python="3.12")
def serve(session: nox.Session) -> None:
    _install(session)
    session.run("icd", "serve")

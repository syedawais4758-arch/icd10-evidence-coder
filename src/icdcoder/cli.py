"""icd - train, evaluate and serve the evidence coder."""
from __future__ import annotations

import json
from pathlib import Path

import typer

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def train(encoder: str = "emilyalsentzer/Bio_ClinicalBERT", out: str = "artifacts/coder", n_train: int = 2000,
          n_eval: int = 400, epochs: int = 4, batch_size: int = 16, loss: str = "asl", alpha: float = 0.05,
          desc_init: bool = True, max_chunks: int = 4):
    """Fine-tune the PLM-ICD label-attention coder and write report.json."""
    from .models.train import train as _train

    rep = _train(encoder, out, n_train=n_train, n_eval=n_eval, epochs=epochs, batch_size=batch_size, loss=loss,
                 alpha=alpha, desc_init=desc_init, max_chunks=max_chunks)
    typer.echo(json.dumps(rep["test"], indent=2))


@app.command("train-retriever")
def train_retriever(base: str = "emilyalsentzer/Bio_ClinicalBERT", out: str = "artifacts/retriever", epochs: int = 5):
    """Contrastive fine-tuning of the code search bi-encoder; reports held-out synonym recall@5."""
    from .models.retriever import CodeRetriever
    from .ontology.icd10cm import Ontology

    r = CodeRetriever(base, Ontology.default())
    before = r.recall_at_k(5)
    losses = r.fit(epochs=epochs)
    after = r.recall_at_k(5)
    r.save(out)
    rep = {"base": base, "heldout_recall@5_before": before, "heldout_recall@5_after": after, "final_loss": losses[-1]}
    Path(out, "report.json").write_text(json.dumps(rep, indent=2))
    typer.echo(json.dumps(rep, indent=2))


@app.command()
def code(note_file: Path, artifact_dir: str = "artifacts/coder"):
    from dataclasses import asdict

    from .inference.coder import ICDCoder

    typer.echo(json.dumps(asdict(ICDCoder(artifact_dir).code(note_file.read_text())), indent=2))


@app.command()
def sample(n: int = 3, seed: int = 123):
    """Print synthetic encounters with gold codes (useful for demos)."""
    from .data.synth import make_dataset

    for e in make_dataset(n, seed=seed):
        typer.echo(json.dumps({"text": e.text, "codes": e.codes, "distractors": e.distractor_codes}, indent=2))


@app.command()
def serve(host: str = "0.0.0.0", port: int = 8000):
    import uvicorn

    uvicorn.run("icdcoder.api.main:app", host=host, port=port)


if __name__ == "__main__":
    app()

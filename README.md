# Doc Indexer

Production-style Python project for indexing a local document corpus into two SQLite
indexes: fixed-window chunks and structural chunks.

## Layout

- `src/doc_indexer/`: loader, chunkers, embedders, storage, report builder, CLI.
- `tests/`: `unittest` coverage for loader, chunkers, storage, use case, and CLI smoke.
- `outputs/`: runtime artifacts written by the build command.

## Run

From the repository root:

```bash
python3 -m unittest discover -s tests
python3 -m doc_indexer build \
  --corpus /Users/artemkolganov/Desktop/android_architecture_corpus \
  --out outputs/android_architecture \
  --overwrite \
  --fake-embedder
```

If your interpreter does not pick up the local `src/` layout automatically, use:

```bash
PYTHONPATH=src python3 -m doc_indexer build --corpus ... --out ... --overwrite
```

## CLI flags

- `--model-name`
- `--batch-size`
- `--fixed-window-words`
- `--fixed-overlap-words`
- `--structural-max-section-words`
- `--structural-overlap-words`
- `--overwrite`
- `--fake-embedder`

The real embedder uses `sentence-transformers/all-MiniLM-L6-v2` by default and loads
the dependency lazily on first embedding call.

## GUI

Local dashboard for inspecting the generated artifacts:

```bash
python3 -m doc_indexer.gui \
  --fake-embedder \
  --corpus /Users/artemkolganov/Desktop/android_architecture_corpus \
  --out outputs/android_architecture
```

Real model mode:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
python -m doc_indexer.gui \
  --corpus /Users/artemkolganov/Desktop/android_architecture_corpus \
  --out outputs/android_architecture_real
```

The real mode uses `sentence-transformers/all-MiniLM-L6-v2` and may download the
model on the first rebuild.

Use `Reset Results` to delete generated output, then adjust the chunking settings
and rebuild. Reset removes only the generated indexes and reports; it does not
touch the corpus or the Hugging Face model cache.

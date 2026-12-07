# Gleeful Search documentation

The [documentation home](docs/index.md) links to the user guides. MkDocs uses the Markdown files in `docs/` to build the website.

From the repository root, create a virtual environment and start the preview.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r docs/requirements.txt
mkdocs serve -f docs/mkdocs.yml
```

Open [the local preview](http://127.0.0.1:8000/). Run `mkdocs build --strict -f docs/mkdocs.yml` to validate links and generate the static website in `docs/site/`.

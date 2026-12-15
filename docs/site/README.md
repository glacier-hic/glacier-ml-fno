# The glacier-ml-fno site

MkDocs Material, the same design as [GLACIER's site](https://glacier-hic.github.io/glacier/).

    pip install -e "python[docs]"        # once, in the venv
    mkdocs serve -a 0.0.0.0:8010         # from the repository root; http://<host>:8010/
    mkdocs build --strict                # into _site/

The pages are under `docs/site/`; the navigation is in `mkdocs.yml`. The guides in `docs/` and
the notes in `docs/notes/` are the sources many pages are written from.

`mkdocs-llmstxt` also writes `/llms.txt`, `/llms-full.txt` and every page as Markdown: a page
added to the nav needs a line in the plugin's `sections` in `mkdocs.yml` (`--strict` fails otherwise).

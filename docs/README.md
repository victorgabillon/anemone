# Building the Anemone documentation

From the repository root, install the documentation extra in a Python 3.14
virtual environment and build the HTML site.

```sh
python -m pip install -e '.[docs]'
make -C docs html
```

Open `docs/build/html/index.html` to read the result. Read the Docs uses
[its repository configuration](../.readthedocs.yaml) and the pinned
[documentation requirements](requirements.txt) for hosted builds.

## Editing a guide

The [Sphinx index](source/index.rst) lists the published guides. Edit the
corresponding Markdown or reStructuredText page in `docs/source/`. To publish
a new page, add its filename without the extension to the index's `toctree`.
MyST handles Markdown and Sphinx autodoc imports the installed package for API
documentation.

The [reachable observations guide](source/reachable_evidence.md) includes a
standalone example, live-tree and snapshot adapters, and the incremental
update contract. The [prepared evaluator guide](prepared_evaluator.md) is a
repository guide outside the Sphinx source directory.

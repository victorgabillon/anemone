(documentation-maintenance)=

# Contribute to the documentation

Start with the reader's task: a tutorial teaches one complete activity, a how-to
solves a practical problem, an explanation develops understanding, and reference
states a precise contract. Keep these needs distinct without creating tiny pages
that only repeat navigation.

## Preview a change

Use Python 3.14 and the documentation-only pins in `docs/requirements.txt`.
Dependency setup is separate from previewing; reuse a compatible tools environment
before creating another one. Installing these requirements does not install
Anemone, Torch, Qt, GPU runtimes or game backends.

```bash
python -m pip install -r docs/requirements.txt
```

From the repository root, build with strict warnings:

```bash
python -m sphinx -W --keep-going -b html -c docs . docs/_build/html
```

Open `docs/_build/html/index.html`. For browser features that require a local
origin, serve that directory with the standard library:

```bash
python -m http.server --directory docs/_build/html 8000 --bind 127.0.0.1
```

The site uses one Sphinx/MyST build and the Furo theme. No Node project, generated
frontend or scientific execution is required. Search is built locally by Sphinx.
Code remains selectable when clipboard support or JavaScript is unavailable.

## Add or change a page

The Sphinx source directory is the repository root. `index.rst` is the landing
page; `docs/conf.py` has an explicit `include_patterns` list. Add a maintained
page to that list and to the appropriate toctree in `index.rst`. Preserve existing
paths and explicit labels when changing a heading. Retained research reports
belong in [history](history.md), not ordinary how-to navigation.

The API reference uses Sphinx `literalinclude` to read signatures from source.
It does not import runtime modules or fake optional dependencies. Keep explanatory
arguments, defaults, return values and failure contracts next to the signature;
a source excerpt alone is not useful reference documentation.

Hosted source links use `READTHEDOCS_GIT_COMMIT_HASH` or `GITHUB_SHA`. A local build
without either links to `main`; set `GITHUB_SHA` to the reviewed commit when
producing a reproducible review artifact. Never leave a stale hard-coded revision
in the configuration.

## Maintain examples and illustrations

`docs/examples/first_search.py` is the authoritative executable tutorial source.
The tutorial includes its marked sections; `tests/test_documentation_example.py`
checks the same script through the real public runtime. Run this focused test in
a compatible existing Anemone development environment, separately from the
documentation-only build:

```bash
python -m pytest -q -x --no-cov tests/test_documentation_example.py
```

The original SVGs in `docs/_static/diagrams/` use local system fonts, explicit
labels and both light/dark palettes. Edit the SVG source directly; there is no
required graphics generator. Preserve its `title`, `desc`, page alt text and
numerical agreement with the explanation. Narrow-screen diagrams scroll inside
the figure and remain available as ordinary image files. Test keyboard scrolling.

Review at desktop, narrow laptop and mobile widths. Check light/dark mode,
keyboard navigation, search results, copy controls, tables, code scrolling and
image descriptions. Keep the small CSS/JavaScript files understandable; avoid
adding an extension for a component that ordinary document markup can express.

## Checks, dependencies and versions

The dedicated docs workflow and Read the Docs use the same requirements and
strict command. Keep `docs/requirements.txt`, the `docs` and `dev` extras, and
Dependabot's development group coherent when changing tools. Existing
`scripts/ci_pins.py` checks shared CI tool identities; it is not a substitute for
checking the documentation pins and theme compatibility.

Run the repository's pinned non-mutating Ruff format/lint checks for changed
Python and the repository-wide publication gate. Runtime/typing/installed-package
acceptance remains separate; a successful HTML build does not qualify behavior.
No notebook execution, scientific launch or unbounded external link crawl is
part of the documentation build.

`latest` follows the default branch; `stable` follows the highest eligible release
tag. PR previews require configured project integration. Read the Docs settings,
release tags and package publication are separate administrative actions. Never
move an old tag to make its documentation look newer.

For wider development policy, consult [AGENTS.md](../AGENTS.md),
[Tox configuration](../pyproject.toml) and the
[CI workflow](../.github/workflows/ci.yaml).

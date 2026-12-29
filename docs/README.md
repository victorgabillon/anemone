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

For a beginner page, introduce a concrete problem, illustrate it and explain the
result before naming the search concepts. Keep complete programs distinct from
explanatory excerpts.

`docs/examples/first_search.py` owns the shared seven-position game and construction
helpers. `selective_search.py` and `checkpoint_search.py` import those helpers;
each companion is the authoritative source for its own tutorial.
The tutorial includes its marked sections; `tests/test_documentation_example.py`
checks the same script through the real public runtime. Run this focused test in
a compatible existing Anemone development environment, separately from the
documentation-only build:

```bash
python -m pytest -q -x --no-cov tests/test_documentation_example.py
```

The seven original diagrams retain their desktop compositions and have compact
`-mobile.svg` companions selected by ordinary HTML `picture` elements. The
[diagram editing notes](_static/diagrams/README.md) explain coordinates, colors
and labels. No graphics generator is required. Keep title/description, image alt
text and numerical examples aligned. Simple diagrams must fit a phone without
sideways scrolling; do not lower text size to conceal overflow.

`docs/_includes/first-search.html` contains the two verified result states used
on both the homepage and tutorial. Its data attributes are checked against the
real Python example. JavaScript only switches visibility and announces changes;
without it, both states remain readable. Preserve native keyboard buttons, the
live region and reduced-motion behavior. There is no browser search engine.
The homepage initially shows estimates only; keep the answer inside the revealed
state. The optional “About these results” disclosure explains the display convention.

The supplied mascot wordmarks in `docs/_static/brand/` identify the sidebar;
Furo selects their light or dark version. The compact mascot also appears in the
mobile header. The original transparent `docs/_static/anemone.svg` remains the
favicon, as specified by the identity kit. Keep its five tips, shared base and
intertwined paths legible at 16 and 24 px. The reading palette lives in
`docs/conf.py`; interactive examples use the matching colours in `anemone.css`.
Diagram green and blue still distinguish terminal outcomes and updates.

The first tutorial has native Sphinx index entries for `first search` and
`quickstart`, making those queries find the introduction before incidental
mentions in advanced pages. No custom search engine or scoring script is used.

The second tutorial's `docs/examples/subtraction_game.py` is independent of the
toy adapters. Its small games are checked against an analytic solution.
`compare_selectors.py` reuses `first_search.py` and reports a fixed two-step trace,
not a benchmark. Checkpoint example verification uses explicit exceptions so
normal and optimized Python both perform all checks.

Context-dependent excerpts carry the `code-fragment` class; complete copyable
programs carry `copyable`. The copy enhancement adds buttons only to shell
commands and explicitly complete files. Expected output and API signatures have
no copy button. Preserve these distinctions when adding a learning example.
`docs/_includes/backup.html` contains three fixed arithmetic states; it uses the
existing demo enhancement and remains fully readable without JavaScript.

Equations use MyST's standard `math` directive and role. A small renderer in
`conf.py` delegates conversion to Docutils' bundled TeX-to-MathML implementation.
It needs no MathJax, TeX executable, downloaded fonts or CDN. Use its supported
TeX subset, keep verbal equivalents, and build with warnings as errors. Modern
browsers render native MathML; test light/dark, offline and no-JavaScript views.
Equation numbering/cross-references are not used by this small renderer.

Review at 320, 390, 768, 1024 and 1440px widths. Check light/dark mode,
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

## Replace the visual identity

The supplied assets in `docs/_static/brand/` come from the owner-provided
`Valanga-Anemone.zip` identity kit:

- `Anemone-horizontal.svg` and `Anemone-dark.svg`: light and dark sidebar and
  README wordmarks, selected through Furo's `light_logo` and `dark_logo` options
  and the README's `picture` element.
- `Anemone-horizontal.png`: the README fallback for Markdown hosts that do not
  support SVG or theme selection.
- `Anemone.svg`: the transparent companion mascot used in the mobile header.

Preserve supplied assets exactly. Their lettering is vector paths, so no font
installation or generated icon bundle is needed. The kit deliberately retains
the original five-path `docs/_static/anemone.svg` as the documentation favicon;
this remains separate from the companion mascot. Keep its transparent background
and light/dark palette. Check the README, sidebar and mobile header in both themes,
and the favicon at 16 and 24 px. The project name remains accessible as image alt
text and mobile header text.

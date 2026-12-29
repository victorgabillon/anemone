"""Build curated documentation without importing scientific runtimes."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING

from docutils import nodes
from docutils.writers.html5_polyglot import HTMLTranslator as DocutilsHTMLTranslator
from sphinx import addnodes
from sphinx.util import logging

if TYPE_CHECKING:
    from sphinx.application import Sphinx
    from sphinx.writers.html5 import HTML5Translator

repository_root = Path(__file__).resolve().parent.parent
with (repository_root / "pyproject.toml").open("rb") as metadata_file:
    metadata = tomllib.load(metadata_file)["project"]
project = "Anemone"
author = "Victor Gabillon"
release = metadata["version"]
extensions = ["myst_parser", "sphinx.ext.extlinks"]
root_doc = "index"
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
include_patterns = [
    "docs/native_rust.md",
    "docs/native_neural.md",
    "docs/native_consumer.md",
    "docs/native_interop.md",
    "docs/native_readiness.md",
    "specs/morpion-features-v1.md",
    "specs/search-v1.md",
    "specs/recovery-v1.md",
    "specs/stochastic-v1.md",
    "specs/parity.md",
    "index.rst",
    "docs/getting_started.md",
    "docs/build_your_game.md",
    "docs/concepts.md",
    "docs/values.md",
    "docs/graphs.md",
    "docs/exploration.md",
    "docs/rollouts.md",
    "docs/integrating.md",
    "docs/configuration.md",
    "docs/recovery.md",
    "docs/api.rst",
    "docs/ecosystem.md",
    "docs/history.md",
    "docs/README.md",
    "docs/source/search_iteration_architecture.rst",
    "docs/selective_rollouts.md",
    "docs/checkpoint_rollout_rng.md",
    "docs/sharded_checkpoint_materialization.md",
    "docs/linoo_alternating.md",
    "docs/prepared_evaluator.md",
    "docs/source/reachable_evidence.md",
    "docs/source/statistical_estimates.md",
    "docs/source/debug_live_session.rst",
    "docs/debug_gui.md",
    "docs/debug_toy_scenarios.md",
    "docs/source/profiling_foundation.md",
]
exclude_patterns = ["**/_build/**", "**/.tox/**", "**/.venv/**"]
myst_heading_anchors = 4
html_theme = "furo"
html_favicon = "_static/anemone.svg"
html_math_renderer = "native_mathml"
html_title = f"{project} {release}"
html_show_copyright = False
html_theme_options = {
    "sidebar_hide_name": True,
    "light_logo": "brand/Anemone-horizontal.svg",
    "dark_logo": "brand/Anemone-dark.svg",
    "light_css_variables": {
        "color-brand-primary": "#722C57",
        "color-brand-content": "#5B38B3",
        "color-sidebar-link-text": "#5B38B3",
        "color-sidebar-link-text--top-level": "#5B38B3",
        "color-background-primary": "#FFFFFF",
        "color-background-secondary": "#F7F8FA",
        "color-foreground-primary": "#24292F",
        "color-foreground-secondary": "#57606A",
        "color-background-border": "#DDE1E6",
    },
    "dark_css_variables": {
        "color-brand-primary": "#E7A8C6",
        "color-brand-content": "#C3AFFF",
        "color-sidebar-link-text": "#C3AFFF",
        "color-sidebar-link-text--top-level": "#C3AFFF",
        "color-background-primary": "#181A1D",
        "color-background-secondary": "#222529",
        "color-foreground-primary": "#ECEFF2",
        "color-foreground-secondary": "#BFC6CE",
        "color-background-border": "#3D444D",
    },
}
html_static_path = ["_static"]
html_css_files = ["anemone.css"]
html_js_files = ["copy-code.js"]
pygments_style = "friendly"
pygments_dark_style = "monokai"

source_revision = (
    os.environ.get("READTHEDOCS_GIT_COMMIT_HASH")
    or os.environ.get("GITHUB_SHA")
    or "main"
)
extlinks = {
    "source": (
        f"https://github.com/victorgabillon/anemone/blob/{source_revision}/%s",
        "%s",
    )
}


def _link_retained_sources(app: Sphinx, doctree: nodes.document) -> None:
    """Link excluded Markdown/RST to exact Git source without publishing it as a guide."""
    prefix = extlinks["source"][0].split("%s", 1)[0]
    for reference in doctree.findall(nodes.reference):
        uri = reference.get("refuri", "")
        if uri.startswith(prefix):
            target = uri[len(prefix) :].split("#", 1)[0]
            if not (repository_root / target).is_file():
                logging.getLogger(__name__).warning(
                    "Missing API source: %s", target, location=reference
                )
    for node in doctree.findall(addnodes.pending_xref):
        target = node.get("reftarget", "")
        if node.get("refdomain") != "doc" or target in app.env.found_docs:
            continue
        for suffix in (".md", ".rst"):
            path = repository_root / (target + suffix)
            if not path.is_file() or not path.resolve().is_relative_to(repository_root):
                continue
            relative = path.relative_to(repository_root).as_posix()
            fragment = node.get("reftargetid")
            url = extlinks["source"][0] % relative
            if fragment:
                url += "#" + fragment
            node.replace_self(nodes.reference("", "", *node.children, refuri=url))
            break


def _render_mathml(
    translator: HTML5Translator, node: nodes.math | nodes.math_block
) -> None:
    """Use Docutils' bundled TeX-to-MathML conversion; no browser script or network."""
    translator.math_output = "mathml"
    translator.math_options = []
    DocutilsHTMLTranslator.visit_math(translator, node)


def setup(app: Sphinx) -> dict[str, bool]:
    """Keep archived sources reachable; unresolved or missing links still warn."""
    app.add_html_math_renderer(
        "native_mathml",
        inline_renderers=(_render_mathml, None),
        block_renderers=(_render_mathml, None),
    )
    app.connect("doctree-read", _link_retained_sources)
    return {"parallel_read_safe": True, "parallel_write_safe": True}


html_baseurl = os.environ.get("READTHEDOCS_CANONICAL_URL", "")
html_context = {
    "display_github": True,
    "github_user": "victorgabillon",
    "github_repo": "anemone",
    "github_version": source_revision,
    "conf_py_path": "/",
}

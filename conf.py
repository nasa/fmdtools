#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
import os
import sys
import re
sys.path.insert(0, os.path.abspath('/src'))
try:
    import fmdtools
except ModuleNotFoundError as e:
    raise Exception("Are you regenerating docs from an editable install?") from e

from myst_sphinx_gallery import GalleryConfig, FilesConfig, GalleryThumbnailConfig

# -- Project information -----------------------------------------------------

project = 'fmdtools'
copyright = '2024, United States Government as represented by the Administrator of the National Aeronautics and Space Administration. All Rights Reserved'
author = 'fmdtools developers'

# The full version, including alpha/beta/rc tags
release = '2.7.2.dev0'
version = release

docs_versions = ["dev", "2.5.7", "2.4.0", "2.3.3", "2.2.3", "2.1.3"]

# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = ['sphinx.ext.autodoc', 'sphinx.ext.napoleon', 'sphinx.ext.intersphinx',
              'sphinx.ext.autosummary', 'sphinx.ext.intersphinx', 'sphinx.ext.autosectionlabel',
              "myst_nb", "sphinx.ext.githubpages", "myst_sphinx_gallery",
              "sphinx_multiversion"]

# "gaphor.extensions.sphinx"
# gaphor_models = "/docs-source/figures/uml/module-reference-diagrams.gaphor"
myst_enable_extensions = ["html_image", "html_admonition"]

# makes it so notebooks don't re-execute
nb_execution_mode = "off"

# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store', 'docs/', 'fmdtools-dev/', 'jupyter_execute/', '**.ipynb_checkpoints', '.venv', 'jupyter_execute', '*.html']


# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = 'sphinx_rtd_theme'

html_context = {
    'current_version': {
        'version': version,
    },
}


html_theme_options = {"logo_only": True,
                      "collapse_navigation": False,
                      'version_selector': True,
                      'github_url': 'https://github.com/nasa/fmdtools'}

html_favicon = 'docs-source/figures/logo/fmdtools_ico.ico'

html_logo = 'docs-source/figures/logo/logo-main.svg'

html_context = {"display_github": True,  # Integrate GitHub
                "github_user": "nasa",  # Username
                "github_repo": "fmdtools",  # Repo name
                "github_version": "main",  # Version
                "conf_py_path": "/",  # Path in the checkout to the docs root
                "custom_versions": True,
                "versions": [[v, "link to "+v] for v in docs_versions]
                }

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ['_static']


# -- Sphinx-Multiversion Options----------------------------------------------

# ONLY build specific supported releases
escaped_versions = "|".join(re.escape(v) for v in docs_versions if v!="dev")
smv_tag_whitelist = f"^({escaped_versions})$"

# ONLY build dev branch
smv_branch_whitelist = r'^(dev)$'

# Do not build remote tracking branches if you don't need them
smv_remote_whitelist = None 

# Do not fetch updates from remotes during the build
smv_released_pattern = r'^tags/.*$'


# -- Options for MyST-Gallery

myst_sphinx_gallery_config = GalleryConfig()
myst_sphinx_gallery_files_config = FilesConfig(
    named_config={"last_nb_thumbnail": GalleryThumbnailConfig(thumbnail_strategy="last")},
    files_config={"last_nb_thumbnail": ["examples/airport_taxiway/paper_jcise_dsa.ipynb",
                                        "examples/airspacelib/wildfire_response/demo_wildfire.ipynb",
                                        "examples/multirotor_drone/tutorial_fmdtools_basics.ipynb",
                                        "examples/navigating_rover/demo_degradation.ipynb"]}
)


# -- Latex Option ---------------

latex_engine = 'xelatex'

# Setup for module-level license removal (must use 12-line apache template)
def setup(app):
    from sphinx.ext.autodoc import cut_lines
    app.connect('autodoc-process-docstring', cut_lines(0, post=12, what=['module']))
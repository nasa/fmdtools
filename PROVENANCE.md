# Provenance and Dependencies

This file documents the origin of fmdtools.

## Upstream Dependencies

Full license checking is performed at each tests and documented in [`tests/licensecheck.md/tests/licensecheck.md`](tests/licensecheck.md/licensecheck.md).

Below we have provided some tracking/description of the licenses required for these dependencies.

fmdtools requires `Python 3.14` and depends directly on the packages below (see pyproject.toml). Note that the use of these dependencies is governed by their respective licenses, which may be obtained at the provided links.

```
scipy
# license: (BSD-new) https://www.scipy.org/scipylib/license.html
tqdm
# license: (mixed MPL/MIT) https://github.com/tqdm/tqdm/blob/master/LICENCE
networkx
# license: (BSD-new) https://raw.githubusercontent.com/networkx/networkx/master/LICENSE.txt
numpy < 2.0
# license: (BSD) https://numpy.org/doc/stable/license.html
matplotlib
# license: (mixed) https://matplotlib.org/stable/users/license.html
pandas[all]
# license: (BSD 3-clause) https://pandas.pydata.org/pandas-docs/stable/getting_started/overview.html#license
ordered-set
# license: (MIT) https://github.com/rspeer/ordered-set/blob/master/MIT-LICENSE
dill 
# license: (MIT) https://github.com/uqfoundation/dill/blob/master/LICENSE
recordclass == 0.22.1
# license: (MIT) https://github.com/intellimath/recordclass/blob/main/LICENSE.txt
pytest
# license: (MIT) https://docs.pytest.org/en/7.3.x/license.html
graphviz
# license: (MIT) https://github.com/xflr6/graphviz/blob/master/LICENSE.txt
shapely
# license: (BSD 3-clause) https://github.com/shapely/shapely/blob/main/LICENSE.txt
```

Since these are direct dependencies, they are installed automatically along with fmdtools when the user calls `pip install fmdtools`.

Some additional indirect dependencies (listed below) may be needed for development/testing of the code, or for specific notebooks provided various installation options for fmdtools (e.g. `pip install fmdtools[all]`).  Note that the use of these dependencies is governed by their respective licenses, which may be obtained at the provided links.
```
deap
# used for optimization of rover faults
# license: (LGPL-3.0) https://github.com/DEAP/deap/blob/master/LICENSE.txt
# the LGPL license and installation instructions are provided in ~/examples/navigating_rover/readme.rst
pymoo
# used for optimization of tank and rover examples
# license: (Apache 2.0) https://github.com/anyoptimization/pymoo/blob/main/LICENSE
scikit-learn
# used for rover mode notebook
# license: (BSD-3 Clause) https://github.com/scikit-learn/scikit-learn?tab=BSD-3-Clause-1-ov-file#readme
multiprocess
# used for parallism tutorial profiling
# license: (BSD-3 Clause) https://github.com/uqfoundation/multiprocess/blob/master/LICENSE
pathos
# used for parallelism tutorial profiling
# license: (BSD-3 Clause) https://github.com/uqfoundation/pathos/blob/master/LICENSE
adjustText
# used for taxiway visualizations
# license: (MIT) https://github.com/Phlya/adjustText?tab=MIT-1-ov-file#readme
jinja2
# used for formatting certain tables
# license: (BSD-3 Clause) https://github.com/pallets/jinja/blob/main/LICENSE.txt 
pyproj
# used for projecting world coordinate systems in the airspacelib aircraft landing model
# license: (MIT) https://github.com/pyproj4/pyproj?tab=MIT-1-ov-file
```

Further dependencies are used in the fmdtools development environment and can be used to test the software and will be installed when a user performs the command `pip install fmdtools --group dev`.
```
nbmake
# used for notebook tests
# license: (Apache 2.0) https://github.com/treebeardtech/nbmake/blob/main/LICENSE
pytest-html  
# used for development test report generation
# license: (MPL-3) https://github.com/pytest-dev/pytest-html/blob/master/LICENSE
coverage
# used for measuring test coverage
# license: (Apache 2.0) https://github.com/nedbat/coveragepy/blob/master/NOTICE.txt
pytest-cov
# used for measuring test coverage
# license: (MIT) https://github.com/pytest-dev/pytest-cov/blob/master/LICENSE
genbadge
# used for generating test badges for the README
# license: (BSD 3-Clause) https://github.com/smarie/python-genbadge/blob/main/LICENSE
```

Further dependencies shown below are used for building the fmdtools documentation. While these are not needed by any user, they are installable via `pip install fmdtools --group docs`.
```
sphinx
# license: (BSD 2-Clause) https://github.com/sphinx-doc/sphinx/blob/master/LICENSE.rst
myst-nb
# license: (BSD 3-Clause) https://github.com/executablebooks/MyST-NB/blob/main/LICENSE
sphinx_rtd_theme
# license: (MIT) https://github.com/readthedocs/sphinx_rtd_theme/blob/master/LICENSE
nbsphinx
# license: (MIT) https://github.com/spatialaudio/nbsphinx/blob/master/LICENSE
myst-sphinx-gallery
# license: (MIT) https://github.com/Fanchengyan/myst-sphinx-gallery/blob/main/LICENSE
sphinx-multiversion
# license (BSD 2-Clause) https://github.com/sphinx-contrib/multiversion/blob/main/LICENSE
```

Finally there are dependencies that the user must install. These are listed below:
```
spyder-kernels
# used for: working with external IDEs - make sure to use the version Spyder asks for!
# license: (MIT) https://github.com/spyder-ide/spyder-kernels/blob/master/LICENSE.txt
# install from: (comes with anaconda) or `uv pip install spyder-kernels`
jupyter notebook
# used for: repository notebooks
# license: (BSD-3) https://jupyter.org/governance/projectlicense.html
# install from: (comes with anaconda) or `uv pip install jupyter`
graphviz
# used for: plotting graphs using graphviz
# license: (CPL 1.0) https://graphviz.org/license/ 
# install from: https://anaconda.org/anaconda/graphviz or https://graphviz.org/download/
```


## Project Lineage

Prior to its development at NASA, fmdtools was developed at the Oregon State University Design Engineering Lab under the MIT License. This project continues to be archived at [https://github.com/DesignEngrLab/fmdtools](https://github.com/DesignEngrLab/fmdtools). See the [Contributors Page](https://fmdtools.readthedocs.io/en/latest/docs-source/Contributions.html#fmdtools-at-osu).
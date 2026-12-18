Planetary observation notebooks
===============================

Can a satellite get two observations to the ground by minute six?
Start with the delivery schedule, then see how equipment failures and
the satellite's choice of images affect what the science team receives.

#. :doc:`How much storage does the pass need? <example>` (``example.ipynb``)
#. :doc:`Which faults cost the most packets? <demo_risk_analysis>`
   (``demo_risk_analysis.ipynb``)
#. :doc:`Why did the satellite miss a target? <demo_satellite>`
   (``demo_satellite.ipynb``)

.. toctree::
   :hidden:

   example
   demo_risk_analysis
   demo_satellite

The notebooks include the figures and results. The schedule and fault
rates are illustrative. The image example uses handwritten digits bundled
with scikit-learn so you can check the predictions against known labels.

Run the notebooks locally
-------------------------

From the repository root, install the example dependencies and start Jupyter::

    python -m pip install -e ".[examples]" jupyterlab nbconvert ipykernel
    python -m jupyter lab examples/planetary_observation

Select the same Python environment as the kernel and run the cells in order.
No additional downloads are needed. The final cells of the walkthrough can
save all five figures and seven tables to a new directory.

To run the walkthrough without a browser, save a separate copy::

    python -m jupyter nbconvert --execute --to notebook --ExecutePreprocessor.timeout=180 --output-dir satellite-output examples/planetary_observation/demo_satellite.ipynb

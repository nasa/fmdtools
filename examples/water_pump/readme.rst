Water Pump
+++++++++++++++++++++++++++++++++++++++++++++

This is an example of a simple pump model used to demonstrate various capabilities of fmdtools. This includes a tutorial notebook, demonstration of plot capabilities, optimization and stochastic modeling.

Further description and use of the model is given in the provided notebooks:

.. base-gallery::
   :caption: Water Pump
   :tooltip:

   tutorial_fmdtools_basics
   demo_fault_analysis
   tutorial_parallelism
   tutorial_optimization
   tutorial_stochastic_behavior

**References**

Hulse, D, Hoyle, C, Tumer, IY, Goebel, K, & Kulkarni, C. “Temporal Fault Injection Considerations in Resilience Quantification.” Proceedings of the ASME 2020 International Design Engineering Technical Conferences and Computers and Information in Engineering Conference. Volume 11A: 46th Design Automation Conference (DAC). Virtual, Online. August 17–19, 2020. V11AT11A040. ASME. https://doi.org/10.1115/DETC2020-22154


Replay a stochastic replicate
---------------------------------------------

To check a single run without repeating the full parameter sweep, save the
inputs alongside the results and histories. Use a new directory for each run.

.. code-block:: python

    import numpy as np
    from fmdtools.analyze.history import History
    from fmdtools_examples.water_pump.script_replay import run_experiment, replay

    run_experiment("pump_run", seed=42, seed_comb="shared")
    name = "rep0_var_2"
    result, history = replay("pump_run", name)
    original = History.load("pump_run/history.json")
    noise = "fxns.import_ee.r.s.grid_noise"
    np.testing.assert_array_equal(history[noise], original[name + "." + noise])

The example writes ``inputs.json``, ``result.json`` and ``history.json``.
Only ``inputs.json`` is needed to rerun the selected replicate with the same
model and environment. Its scenario entries record the delay, seed and
weight for each result prefix. The delay overrides the pump's default.

Package Structure
---------------------------------------------

Models:

- `model_main.py`: Main pump model file

- `model_indiv.py`: Modelling of an individual pump Function outside the context of a FunctionArchitecture.

- `model_stochastic.py`: Modelling of the pump with stochastic behaviors

Scripts and tests:

- `script_parallelism.py`: Some functions for exploring parallel model execution

- `script_jointfaults.py`: Script looking at ways of simulating joint faults in a model

- `test_pump_example`: Examples of tests one might run to verify simulation behavior/setup

- `test_model_stochastic.py`: Tests of fmdtools using the stochastic pump model

- `test_pump.py`: Tests of fmdtools using the pump model

Notebooks:

- `tutorial_fmdtools_basics.ipynb`: Tutorial using pump model.

- `demo_fault_analysis.ipynb`: Demonstration of fault simulation.

- `tutorial_parallelism.ipynb`: Tutorial covering how to use parallel computing.
  
- `tutorial_optimization.ipynb`: Tutorial covering how to use fmdtools optimization methods.

- `tutorial_stochastic_behavior.ipynb`: Tutorial covering how to simulate stochastic models.

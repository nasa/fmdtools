Run the pump in a separate process
==================================

Use this example when a simulator runs as a separate program. The pump
uses the same Python interpreter as fmdtools and needs no other simulator
installation. Run the commands below from the repository root after an
editable install.

1. Send one update
------------------

Run the reservoir calculation directly::

    python -I examples/external_simulation/external_sim.py

Paste the following line, then send end of input with Ctrl+D on macOS or
Linux, or Ctrl+Z followed by Enter on Windows::

    {"time": 1, "dt": 1, "value": 0, "rate": 2}

The pump starts empty and receives 2 litres per second for one second.
The program writes ``{"value": 2.0}`` to standard output and exits.
Here ``time`` is the end of the step in seconds, ``dt`` its duration,
and ``value`` the volume in litres before the step.

2. Let fmdtools run the pump
-----------------------------

Run the three-second simulation::

    python -m fmdtools_examples.external_simulation.model_process

``ProcessPump`` inherits the fault and disturbance handling of
``CoupledFunction``. At each update, ``process_step`` starts a fresh
process, sends the current inputs and waits for one reply. The next
request carries the volume from the previous reply. This keeps the
entire simulation state in fmdtools for copying and reset.

>>> from fmdtools.sim import propagate
>>> from fmdtools_examples.external_simulation.model_process import ProcessPump
>>> model = ProcessPump()
>>> _, history = propagate.nominal(model)
>>> history["s.value"].tolist()
[0.0, 2.0, 4.0, 6.0]

3. Stop the pump and measure the loss
--------------------------------------

Run both stop scenarios and print their FMEA contributions::

    python -m fmdtools_examples.external_simulation.script_process_risk

A stop sets the flow to zero **before** the update at the injection
time. A stop at one second leaves the tank empty. At two seconds the
tank already holds 2 litres.

>>> from fmdtools_examples.external_simulation.pump_scenarios import sample_pump_stops
>>> from fmdtools_examples.external_simulation.script_process_risk import pump_stop_fmea
>>> sample, results, histories = sample_pump_stops(model, staged=True)
>>> for scenario in sample.scenarios():
...     print(histories.get(scenario.name)["s.value"].tolist())
[0.0, 0.0, 0.0, 0.0]
[0.0, 2.0, 2.0, 2.0]
>>> table = pump_stop_fmea(sample, results).as_table()
>>> round(float(table["expected_shortfall"].sum()), 3)
0.045

The example assigns a 1% stop probability per run. Of those stops, 25%
occur at one second and 75% at two seconds. The expected loss per run is
therefore 0.0025 × 6 + 0.0075 × 4 = **0.045 litres**.

4. Substitute your simulator
-----------------------------

In ``model_process.py``, replace the argument list passed to
``subprocess.run`` with the path and arguments for your simulator.
Keep the list form so paths containing spaces work. If your program
uses different fields or units, translate them in ``process_step``.
For example, convert an output in millilitres to litres before returning
``StepResult``. Keep diagnostic messages on standard error.

The example checks for a successful exit, a single finite volume and a
reply within ten seconds. A timeout, failed exit or invalid reply stops
the run before the pump commits the new volume. To simulate a physical
pump failure, inject the ``stopped`` fault.

Starting a process per step suits short demonstrations. A persistent
simulator would also need a way to save, restore and release its state
when fmdtools branches or resets a run.

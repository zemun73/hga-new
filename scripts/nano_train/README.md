# Training the small Nano model

**Rule:** the weights hold only general skill, how to sort a home event. Nothing
about this house goes into them: no entity names, rooms or current values. Those
come at run time from the sensors and HGA memory, as fields of the input line
(`hga_new/nano/tiny.py`):

    above_limit air level=extreme times=many user=important ->

A new device or room therefore needs no retraining. Limits live in HGA too: the
line says how far past the limit a value is, not what the limit was.

Run `hga_nano_colab.ipynb` on a free Colab T4. `make_data.py` holds the policy
the model learns; change it there.

Not wired in yet: the watch still asks the current model in its own format, and
there is no way yet for the user to mark an event `ignore` or `important`.

## Device decisions

`hga_new/nano/act.py` describes a device by what it can do, with memory as
fields; `act_data.py` holds the policy. Guarded kinds (lock, alarm, valve,
unknown) always answer `ask`. Not wired in yet: after training it runs beside
the rules first and switches nothing.

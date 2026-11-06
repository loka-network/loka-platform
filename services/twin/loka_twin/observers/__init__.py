"""Observers: the part that runs on the user's machine.

Everything in here is a compressor, not a model. It reads what the user authorised, counts
things, and emits the few hundred words that become X. The repository, the diffs and the file
bodies never leave the device — what travels is "configs/ accounts for 61% of the changes and
model.py has not moved in thirty days", which is the sentence a judgment can be made from and
which happens to carry almost none of the material it was computed over.

That split is the boss's written line held in code rather than in a policy document: priors,
intent graphs, people graphs and address-book traces do not leave the endpoint. A compressor
that uploaded the repo and let the model work it out would be easier to write and would put
the whole of someone's work on our servers to answer one question a week.
"""

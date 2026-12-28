"""One module per study.  Each exposes ``run(df=None, quick=False) -> dict``.

Every ``run`` writes its figures to ``results/figures`` and its tables to
``results/tables`` and returns the main tables as pandas DataFrames.
"""

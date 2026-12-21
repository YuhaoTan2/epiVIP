"""Shared I/O for source-data workflow steps."""

import pandas as pd


def read(path, columns=None):
    return pd.read_table(path, usecols=columns, float_precision="round_trip")


def write_table(output, table, filename):
    table.to_csv(output / filename, sep="\t", index=False)

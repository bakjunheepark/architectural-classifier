"""Measuring a model: its saved predictions, and every analysis that is run on them.

`evaluate` turns a trained run into prediction tables (one probability per image and style).
Everything else in this package reads those tables, so no analysis needs a GPU or the network.
"""

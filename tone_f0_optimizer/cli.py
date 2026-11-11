"""Command line entry point for the tone F0 optimizer."""
from pathlib import Path

from .run import main as run


def main() -> None:
    run(default_method="global")


def global_main() -> None:
    run(default_method="global")


def adam_main() -> None:
    run(default_method="adam")

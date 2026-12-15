"""Run the original frozen-model command line, including its failure logging."""

import runpy

if __name__ == "__main__":
    runpy.run_module("methods.cli", run_name="__main__")

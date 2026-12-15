# Marigold V2

The included Git bundle contains the unmodified [official Marigold V2 repository](https://github.com/huawei-bayerlab/marigold-v2) at [commit 9926d93b0780de5f64bee20895b25a56a98ffbf8](https://github.com/huawei-bayerlab/marigold-v2/commit/9926d93b0780de5f64bee20895b25a56a98ffbf8).

Run `python main.py setup` at the project root. Git restores the code offline to `third_party/marigold-v2/` after a [SHA-256 check](marigold-v2.bundle.sha256). On later runs the command verifies the commit and checks for changes to tracked files. It leaves existing checkouts in place.

The [license](LICENSE) and [notice](NOTICE) come from the official repository. The bundle excludes model weights, evaluation datasets and Python packages. See [installation instructions](../docs/reproduction.md). The CPU table commands work without restoring this checkout.

# vendor/tiny_voca

A copy of the `tiny_voca` package from [n4ze3m/tiny-voca](https://github.com/n4ze3m/tiny-voca)
(Apache-2.0, see `tiny_voca/LICENSE`) at commit `ca93ad1e35a834a9247347c6821cfeb4c82c6a96`,
with `tiny_voca_patch/gujarati.patch` applied. Only the demo (`demo/app.py`) uses it,
so the demo runs without cloning anything.

The training pipeline does not use this copy: `pipeline/run_all.sh` clones upstream
tiny-voca at the same commit and applies the patch itself.

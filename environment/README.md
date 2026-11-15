# Historical recorded VALAR environment

`python_version.txt`, `torch_versions.txt`, and
`valar_installed_packages.review.txt` record the installed environment
used for the research. The latter is a **raw environment snapshot**, not
a minimal dependency specification. It includes the historical editable
package name `dppin-literature-benchmark==3.2.0`; that is not the public
package name. The release package is `dppin-temporal-benchmark` as
specified in `pyproject.toml`.

Use `pyproject.toml` for first-party package metadata. The other files in
this directory are preserved historical environment records, not packages
to install.

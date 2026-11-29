# Build and publish the Python package

Run from a clean checkout of the approved release commit. Install uv, then build both distributions into a new
directory. The default build makes the wheel from the source distribution.

```sh
uv build --out-dir dist/release-0.1.0
uvx twine check --strict dist/release-0.1.0/ampixa_talkinghead-0.1.0.tar.gz dist/release-0.1.0/ampixa_talkinghead-0.1.0-py3-none-any.whl
```

To publish, the owner needs a verified PyPI account with two-factor authentication, permission to publish
`ampixa-talkinghead`, and a PyPI API token. For the first upload of a new project, create an account-scoped token.
Use a project-scoped token for subsequent releases. Confirm that version 0.1.0 is available before uploading.
PyPI does not allow replacing an uploaded file.

When ready to release, enter the token at Twine's password prompt.

```sh
uvx twine upload --repository pypi --username __token__ dist/release-0.1.0/ampixa_talkinghead-0.1.0.tar.gz dist/release-0.1.0/ampixa_talkinghead-0.1.0-py3-none-any.whl
```

[Python Packaging User Guide](https://packaging.python.org/en/latest/tutorials/packaging-projects/)

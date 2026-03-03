This project needs `uv`, the python project manager.
source code uses `ruff` for formatting and checking.

To generate the documentation UML automatically in the `diagrams` folder:

```bash
uv run pyreverse -o plantuml \
     --output-directory diagrams \
      -p mics_optimization src
```
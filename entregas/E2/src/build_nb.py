"""Convierte pipeline_e2.py (celdas '# %%') en pipeline_e2.ipynb."""
import re, sys, nbformat as nbf
from pathlib import Path
src = Path(__file__).with_name("pipeline_e2.py").read_text()
cells = []
for bloque in re.split(r"^# %%", src, flags=re.M)[1:]:
    if bloque.startswith(" [markdown]"):
        texto = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in bloque.split("\n")[1:]).strip()
        cells.append(nbf.v4.new_markdown_cell(texto))
    else:
        cells.append(nbf.v4.new_code_cell(bloque.split("\n", 1)[1].strip()))
nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, Path(__file__).with_name("pipeline_e2.ipynb"))
print(len(cells), "celdas")

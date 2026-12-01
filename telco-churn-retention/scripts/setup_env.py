"""Cria o .venv do projeto, em Windows, macOS ou Linux.

Uso, a partir da raiz do projeto:
    python scripts/setup_env.py         # notebooks, pipeline e testes
    python scripts/setup_env.py --app   # também o Gradio e o huggingface_hub, para a app
"""
import os
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / ".venv"
PY = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
APP = ["gradio==6.31.0", "huggingface_hub==2.4.0"]


def run(*cmd) -> None:
    """Corre um comando com o Python do .venv e pára se falhar."""
    subprocess.run([str(PY), *cmd], cwd=ROOT, check=True)


def main() -> None:
    """Cria o .venv (ou reaproveita-o), instala tudo e regista o kernel dos notebooks."""
    if sys.version_info[:2] != (3, 13):
        print(f"Aviso: o lock foi gerado com Python 3.13 e este é o {sys.version.split()[0]}.")
    if not PY.exists():
        venv.create(VENV, with_pip=True)

    run("-m", "pip", "install", "--upgrade", "pip")
    run("-m", "pip", "install", "-r", "requirements-lock.txt", "-e", ".")
    if "--app" in sys.argv:
        run("-m", "pip", "install", *APP)

    # O nome tem de ser igual ao kernelspec dos notebooks.
    run("-m", "ipykernel", "install", "--user", "--name", "telco-churn",
        "--display-name", "Telco Churn (.venv)")
    run("-m", "nbstripout", "--install")

    activate = r".venv\Scripts\activate" if os.name == "nt" else "source .venv/bin/activate"
    print(f"\n.venv pronto. Para o ativar: {activate}")


if __name__ == "__main__":
    main()

"""Cria o .venv do projeto, em Windows, macOS ou Linux.

Uso (funciona a partir de qualquer pasta):
    python scripts/setup_env.py         # notebooks, pipeline e testes
    python scripts/setup_env.py --app   # também o Gradio e o huggingface_hub, para a app

O run_pipeline.py chama ensure_venv(): na primeira vez cria o .venv sozinho, e depois
corre sempre com o Python do .venv, mesmo que este não esteja ativado.
"""
import hashlib
import os
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / ".venv"
PY = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
APP = ["gradio==6.31.0", "huggingface_hub==2.4.0"]
STAMP = VENV / "lock-instalado.txt"   # hash do lock da última instalação completa


def lock_hash() -> str:
    """Hash do requirements-lock.txt, para saber se o .venv está atualizado."""
    return hashlib.sha256((ROOT / "requirements-lock.txt").read_bytes()).hexdigest()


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
    STAMP.write_text(lock_hash())   # só no fim: uma instalação interrompida repete-se

    activate = r".venv\Scripts\activate" if os.name == "nt" else "source .venv/bin/activate"
    print(f"\n.venv pronto. Para o ativar: {activate}")


def ensure_venv() -> None:
    """Garante que quem chama corre no .venv do projeto, instalado com o lock atual.

    Cria ou atualiza o .venv se faltar, se uma instalação anterior falhou ou se o lock mudou.
    Se o Python atual não for o do .venv, corre o mesmo comando outra vez com o do .venv.
    Na CI não faz nada (o GitHub Actions define CI=true e instala as dependências no workflow).
    """
    if os.environ.get("CI"):
        return
    if not (STAMP.exists() and STAMP.read_text().strip() == lock_hash()):
        print("A preparar o .venv do projeto (só na primeira vez ou quando o lock muda)...")
        main()
    if Path(sys.prefix).resolve() != VENV.resolve():
        sys.exit(subprocess.run([str(PY), *sys.argv]).returncode)


if __name__ == "__main__":
    main()

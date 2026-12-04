"""Gera os travamentos de inferência do instalador (ET9, T9.3; E29; decisão V-b).

O travamento da raiz (requirements-lock-cu126.txt) descreve o ambiente de
desenvolvimento, com o treino. O instalador só leva a inferência, em duas partes:

- requisitos-comum.txt: tudo menos o torch e o torchvision. Embutido no instalador
  na montagem (T9.5).
- requisitos-torch-cpu.txt e requisitos-torch-cu126.txt: baixados na instalação,
  conforme a máquina tenha ou não GPU NVIDIA (V-b).

Para cada variante, o script cria um ambiente virtual limpo e temporário, instala o
torch do índice oficial do PyTorch e o pacote do produto com as versões do
travamento de desenvolvimento como restrição, e congela o resultado. As duas
variantes precisam dar a mesma parte comum. Os hashes vêm do relatório do pip
(--dry-run --report), sem instalar nada de novo, e o instalador os exige
(--require-hashes).

Uso, na raiz do produto, com o .venv ativo (baixa o torch CUDA, cerca de 2,5 GB,
na primeira vez):
    python packaging/gerar_travamentos.py
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEV_LOCK = ROOT / "requirements-lock-cu126.txt"
OUT_DIR = ROOT / "packaging"
COMMON_FILE = "requisitos-comum.txt"
TORCH_INDEX = "https://download.pytorch.org/whl/{variant}"
VARIANTS = ("cpu", "cu126")
TORCH_PACKAGES = ("torch", "torchvision")
HEADER = ("# Gerado por packaging/gerar_travamentos.py (T9.3); não editar à mão.\n"
          "# Ambiente de inferência do instalador, Python 3.11, Windows x64.\n")


def run(*args: str) -> str:
    """Roda um comando e devolve a saída; falha com a saída visível."""
    result = subprocess.run(args, capture_output=True, text=True, encoding="utf-8")
    if result.returncode != 0:
        print(result.stdout, result.stderr, sep="\n")
        raise SystemExit(f"Falhou: {' '.join(args[:4])} ...")
    return result.stdout


def name_of(line: str) -> str:
    """Nome normalizado do pacote numa linha 'nome==versão'."""
    return re.split(r"==", line, maxsplit=1)[0].strip().lower().replace("_", "-")


def dev_lock() -> tuple[dict[str, str], list[str]]:
    """Versões do torch e do torchvision (sem o sufixo +cu126) e as demais linhas."""
    torch_versions, others = {}, []
    for line in DEV_LOCK.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "--")):
            continue
        name = name_of(line)
        if name in TORCH_PACKAGES:
            torch_versions[name] = line.split("==", 1)[1].split("+", 1)[0]
        else:
            others.append(line)
    return torch_versions, others


def freeze_variant(variant: str, torch_versions: dict[str, str], constraints: Path,
                   pip_pin: str, work: Path) -> list[str]:
    """Ambiente limpo da variante; devolve o pip freeze (sem o próprio pacote)."""
    venv = work / f"venv_{variant}"
    # sys._base_executable: o Python de base, e não o do .venv de desenvolvimento
    run(getattr(sys, "_base_executable", sys.executable), "-m", "venv", str(venv))
    python = str(venv / "Scripts" / "python.exe") if sys.platform == "win32" \
        else str(venv / "bin" / "python")
    run(python, "-m", "pip", "install", "-q", pip_pin)  # o mesmo pip do desenvolvimento
    pins = [f"{name}=={version}+{variant}" for name, version in torch_versions.items()]
    print(f"[{variant}] instalando {', '.join(pins)} ...", flush=True)
    run(python, "-m", "pip", "install", "-q", *pins,
        "--index-url", TORCH_INDEX.format(variant=variant),
        "--extra-index-url", "https://pypi.org/simple")
    print(f"[{variant}] instalando o produto com as restrições do desenvolvimento ...",
          flush=True)
    run(python, "-m", "pip", "install", "-q", "-e", str(ROOT), "-c", str(constraints))
    frozen = run(python, "-m", "pip", "freeze", "--all", "--exclude-editable").splitlines()
    return sorted((line.strip() for line in frozen if line.strip()), key=str.lower)


def with_hashes(python: str, lines: list[str], index: str, work: Path) -> str:
    """Linhas com --hash=sha256, tiradas do relatório do pip (nada é instalado)."""
    requirements = work / "req.txt"
    report = work / "report.json"
    requirements.write_text("\n".join(lines) + "\n", encoding="utf-8")
    run(python, "-m", "pip", "install", "-q", "--dry-run", "--ignore-installed", "--no-deps",
        "--index-url", index, "-r", str(requirements), "--report", str(report))
    hashes = {}
    for item in json.loads(report.read_text(encoding="utf-8"))["install"]:
        info = item["download_info"].get("archive_info", {})
        sha = info.get("hashes", {}).get("sha256") or info.get("hash", "").split("=", 1)[-1]
        if not sha:
            raise SystemExit(f"Sem hash no índice: {item['metadata']['name']}")
        hashes[name_of(item["metadata"]["name"])] = sha
    missing = [line for line in lines if name_of(line) not in hashes]
    if missing:
        raise SystemExit(f"Pacotes sem hash: {missing}")
    return "".join(f"{line} \\\n    --hash=sha256:{hashes[name_of(line)]}\n" for line in lines)


def main() -> None:
    torch_versions, others = dev_lock()
    if set(torch_versions) != set(TORCH_PACKAGES):
        raise SystemExit("O travamento de desenvolvimento não tem torch e torchvision.")
    with tempfile.TemporaryDirectory(prefix="travamentos_") as tmp:
        work = Path(tmp)
        constraints = work / "restricoes.txt"
        constraints.write_text("\n".join(others) + "\n", encoding="utf-8")

        pip_pin = next(l for l in others if name_of(l) == "pip")
        frozen = {v: freeze_variant(v, torch_versions, constraints, pip_pin, work)
                  for v in VARIANTS}
        common = {v: [l for l in lines if name_of(l) not in TORCH_PACKAGES]
                  for v, lines in frozen.items()}
        if common["cpu"] != common["cu126"]:
            raise SystemExit("As variantes deram partes comuns diferentes: "
                             f"{sorted(set(common['cpu']) ^ set(common['cu126']))}")

        python = str(work / "venv_cpu" / ("Scripts/python.exe" if sys.platform == "win32"
                                          else "bin/python"))
        text = with_hashes(python, common["cpu"], "https://pypi.org/simple", work)
        (OUT_DIR / COMMON_FILE).write_text(HEADER + text, encoding="utf-8", newline="\n")
        print(f"{COMMON_FILE}: {len(common['cpu'])} pacotes")
        for variant in VARIANTS:
            lines = [l for l in frozen[variant] if name_of(l) in TORCH_PACKAGES]
            text = with_hashes(python, lines, TORCH_INDEX.format(variant=variant), work)
            name = f"requisitos-torch-{variant}.txt"
            (OUT_DIR / name).write_text(HEADER + text, encoding="utf-8", newline="\n")
            print(f"{name}: {', '.join(lines)}")

        # Pacotes do desenvolvimento que a inferência não leva (conferência visual)
        dev_names = {name_of(l) for l in others}
        print("Fora da inferência:",
              ", ".join(sorted(dev_names - {name_of(l) for l in common['cpu']})))


if __name__ == "__main__":
    main()



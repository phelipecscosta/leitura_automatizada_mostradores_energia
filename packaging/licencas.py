"""Gera docs/licencas_terceiros.md a partir dos pacotes do instalador (ET9, T9.9b).

A tabela sai dos metadados dos próprios pacotes instalados no .venv, nas versões do
requisitos-comum.txt e do torch, e não de uma lista escrita à mão. Os textos fixos
cobrem o que não é pacote Python: o Python embutido, os componentes baixados na
instalação, as ferramentas de montagem e os pesos pré-treinados.

Uso, na raiz do produto, com o .venv ativo:
    python packaging/licencas.py
"""

from __future__ import annotations

import re
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "docs" / "licencas_terceiros.md"
REQUIREMENTS = [ROOT / "packaging" / "requisitos-comum.txt",
                ROOT / "packaging" / "requisitos-torch-cpu.txt"]


def pinned() -> list[tuple[str, str]]:
    """Nome e versão (sem o sufixo +cpu) de cada linha 'nome==versão'."""
    found = []
    for path in REQUIREMENTS:
        for line in path.read_text(encoding="utf-8").splitlines():
            match = re.match(r"^([A-Za-z0-9_.\-]+)==([^\s\\]+)", line)
            if match:
                found.append((match.group(1), match.group(2).split("+")[0]))
    return found


# Pacotes que não declaram a licença nos metadados, conferida no repositório do projeto
CHECKED = {"clr_loader": "MIT (conferida no repositório do projeto; spec 4.2)"}


def license_of(name: str) -> str:
    """Licença declarada pelo pacote: License-Expression, classificador ou License."""
    if name in CHECKED:
        return CHECKED[name]
    try:
        meta = distribution(name).metadata
    except PackageNotFoundError:
        return "não instalado no .venv: conferir"
    if meta.get("License-Expression"):
        return meta["License-Expression"]
    classifiers = [c.split("::")[-1].strip() for c in meta.get_all("Classifier") or []
                   if c.startswith("License ::")]
    if classifiers:
        return "; ".join(classifiers)
    text = (meta.get("License") or "").strip().splitlines()
    return text[0][:60] if text else "não declarada: conferir"


def main() -> None:
    rows = "\n".join(f"| {name} | {version} | {license_of(name)} |"
                     for name, version in sorted(pinned(), key=lambda p: p[0].lower()))
    OUTPUT.write_text(f"""# Licenças de terceiros

O código do NeoVision está sob a licença MIT (arquivo `LICENSE`). O programa instalado
inclui ou usa os componentes abaixo, cada um com a sua licença.

## Pacotes Python incluídos no programa

Gerado por `packaging/licencas.py` a partir dos metadados dos pacotes, nas versões
travadas em `packaging/requisitos-*.txt`. O torch e o torchvision são baixados na
instalação, do índice oficial do PyTorch, na variante de CPU ou de CUDA.

| Pacote | Versão | Licença declarada |
| --- | --- | --- |
{rows}

Observações:

- A variante CUDA do torch, baixada só em computadores com GPU NVIDIA, inclui
  bibliotecas da NVIDIA distribuídas pelo próprio PyTorch, sob os termos da NVIDIA.
- O pacote opencv-python-headless inclui bibliotecas de terceiros próprias, listadas na
  pasta de licenças do próprio pacote; o NeoVision não usa as funções de vídeo.

## Outros componentes

| Componente | Licença | Como entra |
| --- | --- | --- |
| Python 3.11.4 (distribuição embutida) | PSF License | Incluído no programa |
| Microsoft Edge WebView2 Runtime | Termos da Microsoft | Baixado do site da Microsoft na instalação, se faltar |
| Microsoft Visual C++ 2015-2022 Redistributable | Termos da Microsoft | Baixado do site da Microsoft na instalação, se faltar |
| Inno Setup | Licença do Inno Setup (uso comercial permitido) | Gera o instalador |
| rcedit | MIT | Grava o ícone no NeoVision.exe, na montagem; não é instalado |

## Pesos dos modelos

Os pesos do NeoVision (Releases deste repositório) foram treinados a partir de pesos
pré-treinados distribuídos pelo torchvision (BSD-3): a MobileNetV3, pré-treinada no
ImageNet, e o início do SSDlite, pré-treinado no COCO. O torchvision avisa que pesos
pré-treinados podem ter termos próprios, derivados dos conjuntos de dados usados no
treino, e que cabe a quem os usa verificar se o seu uso é permitido. A licença MIT do
NeoVision cobre só o código, e não os pesos.
""", encoding="utf-8", newline="\n")
    print(f"{OUTPUT.relative_to(ROOT)}: {len(pinned())} pacotes")


if __name__ == "__main__":
    main()

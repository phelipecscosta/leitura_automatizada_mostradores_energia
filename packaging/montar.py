"""Monta a pasta do programa que o instalador leva (ET9, T9.5; decisões V-b e P-a).

Resultado em build/NeoVision/ (ignorada pelo Git):

    python/            Python 3.11.4 embutido (o mesmo do desenvolvimento), com as
                       dependências comuns e o pacote do produto em Lib/site-packages,
                       e o NeoVision.exe (pythonw.exe com o ícone do programa)
    modelos/           os três pesos, baixados dos Releases e conferidos pelo SHA-256
                       fixado no código (P-a)
    instalacao/        os travamentos do torch, usados pelo instalador para baixar a
                       variante da máquina (V-b)
    LICENSE.txt, versao.txt, neovision.ico

O torch não entra na pasta: o instalador o baixa (V-b). Para testar a pasta sem o
instalador, --testar cpu (ou cu126) faz uma cópia em build/teste_<variante>/,
instala o torch nela com o mesmo comando que o instalador vai usar e roda a
calibração com uma configuração temporária, fora do repositório.

Uso, na raiz do produto, com o .venv ativo:
    python packaging/montar.py [--testar cpu|cu126]
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGING = ROOT / "packaging"
BUILD = ROOT / "build"
APP = BUILD / "NeoVision"
CACHE = BUILD / "cache"  # downloads reaproveitados entre montagens

PYTHON_VERSION = "3.11.4"
PYTHON_URL = (f"https://www.python.org/ftp/python/{PYTHON_VERSION}/"
              f"python-{PYTHON_VERSION}-embed-amd64.zip")
# Fixado depois da primeira montagem (confiança no primeiro download, por HTTPS)
PYTHON_EMBED_SHA256 = "126802ff9fe787b961ae4d877262e6d6ce807d636295ef429c02e4dfd3e48041"

# Ícone do programa (exceção nominal no .gitignore; desenho do autor, sem dado do cliente)
ICON_SOURCE = PACKAGING / "neovision_icone.png"
ICON_SIZES = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
# rcedit (MIT, projeto Electron): grava o ícone e a descrição no NeoVision.exe
RCEDIT_URL = "https://github.com/electron/rcedit/releases/download/v2.0.0/rcedit-x64.exe"
RCEDIT_SHA256 = "3e7801db1a5edbec91b49a24a094aad776cb4515488ea5a4ca2289c400eade2a"

RELEASE_URL = ("https://github.com/phelipecscosta/leitura_automatizada_mostradores_energia/"
               "releases/download/modelos-v1/{name}")
TORCH_INDEX = "https://download.pytorch.org/whl/{variant}"
TORCH_FILES = {"cpu": "requisitos-torch-cpu.txt", "cu126": "requisitos-torch-cu126.txt"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run(*args: str, env: dict | None = None, cwd: Path | None = None) -> None:
    """Roda um comando mostrando a saída; falha se ele falhar."""
    print(">", " ".join(str(a) for a in args[:6]), "...", flush=True)
    subprocess.run([str(a) for a in args], check=True, env=env, cwd=cwd)


def download(url: str, target: Path) -> Path:
    """Baixa para o cache, se ainda não estiver lá."""
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"Baixando {url}", flush=True)
        partial = target.with_suffix(target.suffix + ".parcial")
        with urllib.request.urlopen(url) as response, open(partial, "wb") as f:
            shutil.copyfileobj(response, f)
        partial.replace(target)
    return target


def enable_site(python_dir: Path) -> None:
    """Liga o site-packages no Python embutido.

    O arquivo python311._pth define o caminho de busca do Python embutido. Por
    padrão, ele não inclui Lib/site-packages e deixa o "import site" comentado.
    """
    pth = next(python_dir.glob("python3*._pth"))
    lines = [line.strip() for line in pth.read_text(encoding="utf-8").splitlines()]
    lines = [line for line in lines if line and line not in ("#import site", "import site")
             and not line.startswith("# Uncomment")]
    lines += ["Lib\\site-packages", "import site"]
    pth.write_text("\n".join(lines) + "\n", encoding="utf-8")


def product_artifacts() -> list[tuple[str, str]]:
    """Nome no Release e SHA-256 aceito pelo código, para os três pesos."""
    from meter_reader.detector import PRODUCT_DETECTOR_SHA256
    from meter_reader.reader_model import PRODUCT_READER_SHA256
    from meter_reader.triage import PRODUCT_TRIAGE_SHA256
    return [("triagem_c4.pt", PRODUCT_TRIAGE_SHA256),
            ("detector_s1.pt", PRODUCT_DETECTOR_SHA256),
            ("leitor_l2-12.pt", PRODUCT_READER_SHA256)]


def build() -> None:
    if APP.exists():
        shutil.rmtree(APP)
    python_dir = APP / "python"
    site_packages = python_dir / "Lib" / "site-packages"

    # 1. Python embutido
    archive = download(PYTHON_URL, CACHE / Path(PYTHON_URL).name)
    digest = sha256(archive)
    if PYTHON_EMBED_SHA256 and digest != PYTHON_EMBED_SHA256:
        raise SystemExit("O Python embutido não corresponde ao SHA-256 fixado.")
    if not PYTHON_EMBED_SHA256:
        print(f"AVISO: fixe PYTHON_EMBED_SHA256 = \"{digest}\"")
    with zipfile.ZipFile(archive) as z:
        z.extractall(python_dir)
    enable_site(python_dir)

    # 2. Dependências comuns, com hashes exigidos, e o pacote do produto
    py = sys.executable  # o pip do .venv (mesma versão e plataforma do embutido)
    run(py, "-m", "pip", "install", "--target", site_packages, "--no-deps",
        "--require-hashes", "-r", PACKAGING / "requisitos-comum.txt", "--no-warn-script-location")
    with tempfile.TemporaryDirectory() as tmp:
        run(py, "-m", "pip", "wheel", ROOT, "--no-deps", "-w", tmp)
        wheel = next(Path(tmp).glob("meter_reader-*.whl"))
        run(py, "-m", "pip", "install", "--target", site_packages, "--no-deps", wheel)

    # 3. Pesos dos Releases, conferidos pelo SHA-256 do código (P-a)
    models = APP / "modelos"
    models.mkdir()
    for name, expected in product_artifacts():
        cached = download(RELEASE_URL.format(name=name), CACHE / "modelos-v1" / name)
        if sha256(cached) != expected:
            cached.unlink()
            raise SystemExit(f"{name}: o arquivo do Release não corresponde ao código.")
        shutil.copy2(cached, models / name)

    # 4. NeoVision.exe: cópia do pythonw.exe com o ícone e o nome do programa, para que
    #    atalhos, barra de tarefas, título da janela e Gerenciador de Tarefas mostrem o
    #    NeoVision, e não o Python (I-2). O Python embutido acha o python311._pth pelo
    #    nome da DLL, então a cópia funciona como o original.
    from PIL import Image
    icon = APP / "neovision.ico"
    Image.open(ICON_SOURCE).convert("RGBA").resize((256, 256), Image.LANCZOS).save(
        icon, sizes=ICON_SIZES)
    rcedit = download(RCEDIT_URL, CACHE / "rcedit-x64.exe")
    rcedit_digest = sha256(rcedit)
    if RCEDIT_SHA256 and rcedit_digest != RCEDIT_SHA256:
        raise SystemExit("O rcedit não corresponde ao SHA-256 fixado.")
    if not RCEDIT_SHA256:
        print(f"AVISO: fixe RCEDIT_SHA256 = \"{rcedit_digest}\"")
    exe = python_dir / "NeoVision.exe"
    shutil.copy2(python_dir / "pythonw.exe", exe)
    run(rcedit, exe, "--set-icon", icon, "--set-version-string", "FileDescription", "NeoVision",
        "--set-version-string", "ProductName", "NeoVision")

    # 5. Travamentos do torch (o instalador baixa a variante da máquina), licença, versão
    (APP / "instalacao").mkdir()
    for name in TORCH_FILES.values():
        shutil.copy2(PACKAGING / name, APP / "instalacao" / name)
    shutil.copy2(ROOT / "LICENSE", APP / "LICENSE.txt")
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                            capture_output=True, text=True).stdout.strip()
    from importlib.metadata import version
    (APP / "versao.txt").write_text(
        f"NeoVision {version('meter-reader')}\ncommit {commit}\n"
        f"Python embutido {PYTHON_VERSION} sha256 {digest}\n", encoding="utf-8")
    size = sum(f.stat().st_size for f in APP.rglob("*") if f.is_file()) / 1e6
    print(f"Pasta montada em build/NeoVision ({size:.0f} MB, sem o torch).")


def install_torch(app: Path, variant: str) -> None:
    """O mesmo comando que o instalador usa para a variante da máquina (V-b)."""
    run(app / "python" / "python.exe", "-m", "pip", "install", "--no-deps", "--require-hashes",
        "--index-url", TORCH_INDEX.format(variant=variant),
        "-r", app / "instalacao" / TORCH_FILES[variant], "--no-warn-script-location")


def test(variant: str) -> None:
    """Cópia da pasta + torch + calibração, isolada do .env e da configuração real."""
    copy = BUILD / f"teste_{variant}"
    if copy.exists():
        shutil.rmtree(copy)
    shutil.copytree(APP, copy)
    install_torch(copy, variant)

    with tempfile.TemporaryDirectory(prefix="neovision_teste_") as tmp:
        settings, output = Path(tmp) / "config", Path(tmp) / "Imagens processadas"
        settings.mkdir()
        output.mkdir()
        models = copy / "modelos"
        (settings / "configuracao.env").write_text(
            f"METER_READER_OUTPUT_DIR={output}\n"
            f"METER_READER_TRIAGE_ARTIFACT={models / 'triagem_c4.pt'}\n"
            f"METER_READER_DETECTOR_ARTIFACT={models / 'detector_s1.pt'}\n"
            f"METER_READER_READER_ARTIFACT={models / 'leitor_l2-12.pt'}\n", encoding="utf-8")
        # Ambiente limpo: sem as variáveis do projeto e do .venv; a pasta de execução
        # fica fora do repositório, para o .env de desenvolvimento não ser encontrado
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("METER_READER_", "PYTHON", "VIRTUAL_ENV"))}
        env["METER_READER_CONFIG_DIR"] = str(settings)
        python = copy / "python" / "python.exe"
        run(python, "-c", "import torch, torchvision, webview, cv2, openpyxl, "
            "meter_reader.ui.app; print('torch', torch.__version__, 'cuda', "
            "torch.cuda.is_available())", env=env, cwd=Path(tmp))
        run(python, "-m", "meter_reader.cli", "calibrar", env=env, cwd=Path(tmp))
        print((settings / "desempenho.json").read_text(encoding="utf-8"))
    print(f"Teste da variante {variant} concluído.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--testar", choices=tuple(TORCH_FILES), default=None,
                        help="Testa a pasta montada com o torch da variante indicada.")
    args = parser.parse_args()
    build()
    if args.testar:
        test(args.testar)


if __name__ == "__main__":
    main()

# Licenças de terceiros

O código do NeoVision está sob a licença MIT (arquivo `LICENSE`). O programa instalado
inclui ou usa os componentes abaixo, cada um com a sua licença.

## Pacotes Python incluídos no programa

Gerado por `packaging/licencas.py` a partir dos metadados dos pacotes, nas versões
travadas em `packaging/requisitos-*.txt`. O torch e o torchvision são baixados na
instalação, do índice oficial do PyTorch, na variante de CPU ou de CUDA.

| Pacote | Versão | Licença declarada |
| --- | --- | --- |
| bottle | 0.13.4 | MIT License |
| cffi | 2.1.1 | MIT-0 |
| clr_loader | 0.3.1 | MIT (conferida no repositório do projeto; spec 4.2) |
| et_xmlfile | 2.0.0 | MIT License |
| filelock | 3.32.3 | MIT |
| fsspec | 2026.7.0 | BSD-3-Clause |
| Jinja2 | 3.1.6 | BSD License |
| MarkupSafe | 3.0.3 | BSD-3-Clause |
| mpmath | 1.3.0 | BSD License |
| networkx | 3.6.1 | BSD-3-Clause |
| numpy | 2.4.6 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| opencv-python-headless | 5.1.0.95 | Apache Software License |
| openpyxl | 3.1.5 | MIT License |
| pillow | 12.3.0 | MIT-CMU |
| pip | 26.2.1 | MIT |
| proxy_tools | 0.1.0 | MIT License |
| pycparser | 3.12 | BSD-3-Clause |
| python-dotenv | 1.2.4 | BSD-3-Clause |
| pythonnet | 3.2.1 | MIT |
| pywebview | 6.2.1 | BSD License |
| setuptools | 78.1.0 | MIT License |
| sympy | 1.14.0 | BSD License |
| torch | 2.14.1 | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND MIT |
| torchvision | 0.29.1 | BSD |
| typing_extensions | 4.16.0 | PSF-2.0 |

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

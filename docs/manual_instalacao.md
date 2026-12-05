# Manual de instalação do NeoVision

Este manual é para quem vai instalar o NeoVision num computador com Windows. Não é
preciso conhecimento técnico: siga os passos na ordem.

## 1. Antes de começar

| Item | Mínimo | Recomendado |
| --- | --- | --- |
| Sistema | Windows 10 (versão 22H2) ou Windows 11, 64 bits | Windows 11 |
| Processador | 4 núcleos | 6 núcleos ou mais |
| Memória | 8 GB | 16 GB |
| Espaço livre em disco | 2 GB sem placa NVIDIA, ou 6 GB com placa NVIDIA, mais o espaço das fotos | SSD |
| Placa de vídeo | Não é necessária | GPU NVIDIA, que o NeoVision usa quando acelera a leitura |
| Internet | Necessária durante a instalação | — |

- **Espaço ocupado depois de instalado:** cerca de 1 GB sem placa NVIDIA e cerca de
  4,5 GB com placa NVIDIA. As fotos não ocupam espaço a mais: o NeoVision as move da
  pasta de origem para a pasta do lote, sem copiar.
- **Tempo:** de 5 a 15 minutos num computador sem placa NVIDIA. Com placa NVIDIA, o
  instalador baixa uma versão maior do PyTorch (cerca de 2,5 GB), e a instalação pode
  levar de 20 a 40 minutos, conforme a internet.
- **Permissão de administrador:** em geral, não é necessária. Ela só é pedida se o
  computador não tiver o componente "Microsoft Visual C++ 2015-2022 Redistributable
  (x64)" (seção 3, passo 6). Se você não tiver essa permissão, peça ao suporte de TI
  que instale esse componente antes, a partir do site da Microsoft:
  <https://aka.ms/vs/17/release/vc_redist.x64.exe>.

## 2. Baixar o instalador

Baixe o arquivo `NeoVision-<versão>-instalador.exe` pelo link que você recebeu. Salve-o
numa pasta do computador, por exemplo em Downloads.

Opcional: para conferir que o arquivo chegou íntegro, abra o PowerShell na pasta do
arquivo e compare o resultado do comando abaixo com o código SHA-256 informado junto
com o link:

```powershell
Get-FileHash .\NeoVision-*-instalador*.exe -Algorithm SHA256
```

## 3. Instalar

1. **Abra o instalador** com dois cliques. Se aparecer a tela azul "O Windows protegeu o
   computador", clique em **Mais informações** e depois em **Executar assim mesmo**.
   O aviso aparece porque o instalador não tem uma assinatura digital paga; ele não
   indica um problema no arquivo.
2. **Licença:** leia, marque "Eu aceito o acordo" e clique em **Avançar**.
3. **Pasta de instalação:** mantenha a sugerida e clique em **Avançar**.
4. **Pasta das imagens processadas:** é onde o NeoVision vai guardar, para cada lote, as
   fotos separadas e a planilha de controle. A sugestão é
   `C:\Users\<seu usuário>\NeoVision\Imagens processadas`. Se escolher outra, **evite
   pastas sincronizadas com a nuvem**, como as do OneDrive: a sincronização deixa o
   processamento lento e copia as fotos para fora do computador.
5. **Atalho na área de trabalho:** marque, se quiser, e clique em **Instalar**.
6. **Componentes da Microsoft:** se o computador não tiver o WebView2 (que desenha a
   janela do NeoVision) ou o Visual C++ (exigido pelo PyTorch), o instalador os baixa
   do site da Microsoft. Para o Visual C++, o Windows pergunta "Deseja permitir que
   este aplicativo faça alterações no seu dispositivo?", com o fornecedor verificado
   **Microsoft Corporation**. Clique em **Sim**.
7. **Etapas automáticas:** o instalador copia os arquivos, baixa o PyTorch e ajusta o
   desempenho a este computador. Nessas etapas a janela pode parecer parada por alguns
   minutos: **não feche o instalador**.
8. **Concluir:** deixe marcado "Abrir o NeoVision" e clique em **Concluir**.

## 4. Conferir a instalação

A janela do NeoVision abre com os botões **Analisar fotos** e **Auditar**. A partir
daí, abra o programa pelo atalho **NeoVision** do menu Iniciar (ou da área de
trabalho). O uso está no [manual de uso](manual_uso.md).

## 5. Problemas e soluções

| O que aparece | O que fazer |
| --- | --- |
| "O Windows protegeu o computador" ao abrir o instalador | Clique em **Mais informações** e em **Executar assim mesmo** (seção 3, passo 1) |
| O antivírus bloqueia ou apaga o instalador | Peça ao suporte de TI para liberar o arquivo |
| "Não foi possível instalar o WebView2 da Microsoft" | Confira a internet e execute o instalador de novo |
| "O NeoVision precisa do Microsoft Visual C++ Redistributable" | Execute de novo e clique em **Sim** no aviso de permissão; sem permissão de administrador, peça ao TI o componente indicado na seção 1 |
| "Baixando o PyTorch ... Essa etapa falhou" | Confira a internet (redes corporativas podem bloquear o site download.pytorch.org) e execute o instalador de novo |
| "Ajustando o desempenho ... Essa etapa falhou" | Execute o instalador de novo; se continuar, envie o arquivo `calibracao.log` indicado na mensagem ao suporte |
| "O NeoVision não conseguiu abrir" ao clicar no atalho | Execute o instalador de novo; se continuar, envie o arquivo `erro_abertura.log` indicado na mensagem ao suporte |

Os registros (logs) da instalação ficam em
`%LOCALAPPDATA%\Programs\NeoVision\instalacao\`, e o da abertura, em
`%LOCALAPPDATA%\Leitura de Medidores\`. Para abrir uma dessas pastas, cole o caminho na
barra de endereço do Explorador de Arquivos.

Ao pedir suporte, envie **só os arquivos de log**. Nunca envie fotos nem planilhas de
controle.

## 6. Onde ficam os arquivos

| O quê | Onde |
| --- | --- |
| Programa | `%LOCALAPPDATA%\Programs\NeoVision` |
| Configuração deste computador (pasta das imagens, ajuste de desempenho, última pasta usada, logo) | `%LOCALAPPDATA%\Leitura de Medidores` |
| Lotes processados (fotos separadas, planilhas e arquivos do sistema) | A pasta escolhida no passo 4 da instalação |

## 7. Atualizar, mudar a pasta das imagens e desinstalar

- **Atualizar:** execute o instalador da versão nova por cima da atual. Os lotes
  processados e a configuração são mantidos.
- **Mudar a pasta das imagens processadas:** execute o instalador de novo e escolha
  outra pasta no passo 4. Os lotes já processados continuam na pasta antiga; mova-os
  com o programa fechado, se quiser.
- **Desinstalar:** em **Configurações > Aplicativos**, procure **NeoVision** e clique em
  **Desinstalar**. A desinstalação apaga o programa, mas **mantém** os lotes processados
  e a pasta de configuração, que podem ser apagados à mão. O WebView2 e o Visual C++
  ficam, porque outros programas também os usam.

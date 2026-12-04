; Instalador do NeoVision (ET9, T9.6; decisões V-b, P-a, L-a', I-a, C-a e S-a).
;
; Leva a pasta montada por packaging/montar.py (build/NeoVision) e, na instalação:
;   1. confere o WebView2 e o runtime do Visual C++ e, se faltarem, baixa e roda os
;      instaladores oficiais da Microsoft (o do Visual C++ pede administrador, só nesse caso);
;   2. baixa o torch de CPU ou o de CUDA, conforme haja driver NVIDIA, com os hashes
;      exigidos (V-b);
;   3. grava o configuracao.env (pasta de saída e pesos) na pasta de configuração;
;   4. calibra o desempenho, que serve também de teste de saúde (C-a).
; Instala por usuário, sem administrador (I-a). O desinstalador preserva as Imagens
; processadas e a pasta de configuração.
;
; [Dados sensíveis] Duas versões (E-b): sem /DLOGO, o instalador neutro, publicado nos
; Releases do produto para a banca; com /DLOGO, o instalador do cliente
; (NeoVision-<versão>-instalador-cliente.exe), entregue só pelo drive, compartilhado com
; os e-mails do cliente, e nunca publicado.
;
; Compilação (ver T9.6 e T9.R): ISCC [/DLOGO=<arquivo do logo> /DLOGOEXT=<.png|.jpg|.svg>]
;                             /DVERSAO=<versão do pyproject> packaging\neovision.iss
; Opção escondida para os ensaios (T9.7): NeoVision-<versão>-instalador.exe /PERFIL=cpu

#ifndef VERSAO
  #define VERSAO "0.1.0"
#endif
#ifdef LOGO
  #ifndef LOGOEXT
    #error Informe também a extensão do logo: /DLOGOEXT=<extensão com ponto>
  #endif
  #define SAIDA "NeoVision-" + VERSAO + "-instalador-cliente"
#else
  #define SAIDA "NeoVision-" + VERSAO + "-instalador"
#endif
#define SRC "..\build\NeoVision"
#define TORCH_INDEX "https://download.pytorch.org/whl/"

[Setup]
AppId={{1BF8DB25-EF82-4FB6-B08F-32AF2FECAA9D}
AppName=NeoVision
AppVersion={#VERSAO}
AppPublisher=Phelipe C. S. Costa (CESAR School)
DefaultDirName={autopf}\NeoVision
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
SetupLogging=yes
LicenseFile={#SRC}\LICENSE.txt
OutputDir=..\build\instalador
OutputBaseFilename={#SAIDA}
UninstallDisplayName=NeoVision
UninstallDisplayIcon={app}\python\NeoVision.exe
SetupIconFile={#SRC}\neovision.ico

[Languages]
Name: "ptbr"; MessagesFile: "compiler:Languages\BrazilianPortuguese.isl"

[Tasks]
Name: "desktopicon"; Description: "Criar um atalho na área de trabalho"; Flags: unchecked

[InstallDelete]
; Cada instalação começa de um Python limpo: nada de versões antigas misturadas
Type: filesandordirs; Name: "{app}\python"

[Files]
Source: "{#SRC}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
#ifdef LOGO
Source: "{#LOGO}"; DestDir: "{localappdata}\Leitura de Medidores\marca"; DestName: "logo_cliente{#LOGOEXT}"; Flags: ignoreversion
#endif

[Icons]
Name: "{autoprograms}\NeoVision"; Filename: "{app}\python\NeoVision.exe"; Parameters: "-m meter_reader.ui.launcher"; WorkingDir: "{app}"; Comment: "Leitura automatizada de medidores de energia"
Name: "{autodesktop}\NeoVision"; Filename: "{app}\python\NeoVision.exe"; Parameters: "-m meter_reader.ui.launcher"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\python\NeoVision.exe"; Parameters: "-m meter_reader.ui.launcher"; WorkingDir: "{app}"; Description: "Abrir o NeoVision"; Flags: postinstall nowait skipifsilent; Check: InstallOk

[UninstallDelete]
; O torch é instalado pelo pip, e não pelo Inno Setup: apagado aqui
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}\instalacao"

[Code]
const
  WebView2Key = 'Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}';
  WebView2Url = 'https://go.microsoft.com/fwlink/p/?LinkId=2124703';
  VCRedistKey = 'SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64';
  VCRedistUrl = 'https://aka.ms/vs/17/release/vc_redist.x64.exe';

var
  OutputPage: TInputDirWizardPage;
  DownloadPage: TDownloadWizardPage;
  Failed: Boolean;

function InstallOk: Boolean;
begin
  Result := not Failed;
end;

{ WebView2 por máquina (HKLM) ou por usuário (HKCU); "0.0.0.0" é instalação removida }
function HasVersion(Root: Integer; Key: String): Boolean;
var
  V: String;
begin
  Result := RegQueryStringValue(Root, Key, 'pv', V) and (V <> '') and (V <> '0.0.0.0');
end;

function WebView2Installed: Boolean;
begin
  Result := HasVersion(HKLM, 'SOFTWARE\WOW6432Node\' + WebView2Key) or
            HasVersion(HKLM, 'SOFTWARE\' + WebView2Key) or
            HasVersion(HKCU, 'Software\' + WebView2Key);
end;

{ Runtime do Visual C++ 2015-2022 x64, versão 14.40 ou mais recente: sem ele, o torch
  não carrega (falha medida na máquina limpa, T9.8) }
function VCRedistInstalled: Boolean;
var
  Installed, Major, Minor: Cardinal;
begin
  Result := RegQueryDWordValue(HKLM64, VCRedistKey, 'Installed', Installed) and
            (Installed = 1) and
            RegQueryDWordValue(HKLM64, VCRedistKey, 'Major', Major) and
            RegQueryDWordValue(HKLM64, VCRedistKey, 'Minor', Minor) and
            ((Major > 14) or ((Major = 14) and (Minor >= 40)));
end;

procedure InitializeWizard;
begin
  OutputPage := CreateInputDirPage(wpSelectDir, 'Pasta das imagens processadas',
    'Onde o NeoVision deve guardar os lotes analisados?',
    'Cada lote ganha uma subpasta com as fotos separadas, a planilha de controle e ' +
    'os arquivos do sistema. Evite pastas sincronizadas com a nuvem, como o OneDrive.',
    False, '');
  OutputPage.Add('');
  OutputPage.Values[0] := GetPreviousData('PastaSaida',
    ExpandConstant('{%USERPROFILE}\NeoVision\Imagens processadas'));
  DownloadPage := CreateDownloadPage(SetupMessage(msgWizardPreparing),
    'Baixando componentes da Microsoft necessários ao NeoVision...', nil);
end;

procedure RegisterPreviousData(PreviousDataKey: Integer);
begin
  SetPreviousData(PreviousDataKey, 'PastaSaida', OutputPage.Values[0]);
end;

{ Antes de copiar os arquivos: sem o WebView2, a janela não abre (E118); sem o runtime
  do Visual C++, o torch não carrega }
function NextButtonClick(CurPageID: Integer): Boolean;
var
  Code: Integer;
  NeedWebView2, NeedVCRedist: Boolean;
begin
  Result := True;
  if CurPageID <> wpReady then
    Exit;
  NeedWebView2 := not WebView2Installed;
  NeedVCRedist := not VCRedistInstalled;
  if not (NeedWebView2 or NeedVCRedist) then
    Exit;
  DownloadPage.Clear;
  if NeedWebView2 then
    DownloadPage.Add(WebView2Url, 'MicrosoftEdgeWebview2Setup.exe', '');
  if NeedVCRedist then
    DownloadPage.Add(VCRedistUrl, 'vc_redist.x64.exe', '');
  DownloadPage.Show;
  try
    try
      DownloadPage.Download;
      if NeedWebView2 then
        Exec(ExpandConstant('{tmp}\MicrosoftEdgeWebview2Setup.exe'), '/silent /install', '',
             SW_HIDE, ewWaitUntilTerminated, Code);
      if NeedVCRedist then
        { Única etapa que pede administrador (I-a): o Windows mostra o aviso de permissão }
        ShellExec('runas', ExpandConstant('{tmp}\vc_redist.x64.exe'),
                  '/install /quiet /norestart', '', SW_SHOW, ewWaitUntilTerminated, Code);
    except
      Log(GetExceptionMessage);
    end;
  finally
    DownloadPage.Hide;
  end;
  if not WebView2Installed then
  begin
    MsgBox('Não foi possível instalar o WebView2 da Microsoft, necessário para a ' +
           'janela do NeoVision. Verifique a conexão com a internet e tente de novo.',
           mbError, MB_OK);
    Result := False;
  end
  else if not VCRedistInstalled then
  begin
    MsgBox('O NeoVision precisa do Microsoft Visual C++ Redistributable, que só pode ser ' +
           'instalado com permissão de administrador, uma única vez. Aceite o aviso de ' +
           'permissão do Windows, ou peça ao suporte de TI para instalar o "Microsoft ' +
           'Visual C++ 2015-2022 Redistributable (x64)", e execute este instalador de novo.',
           mbError, MB_OK);
    Result := False;
  end;
end;

{ cu126 com driver NVIDIA (nvcuda.dll); cpu nos demais casos; /PERFIL=cpu força }
function TorchVariant: String;
begin
  Result := Lowercase(ExpandConstant('{param:PERFIL|auto}'));
  if Result = 'auto' then
    if FileExists(ExpandConstant('{sys}\nvcuda.dll')) then
      Result := 'cu126'
    else
      Result := 'cpu';
end;

{ Roda o Python embutido, sem janela, com a saída num log na pasta instalacao }
function RunPython(const Status, Params, LogName, Hint: String): Boolean;
var
  Code: Integer;
  LogFile: String;
begin
  WizardForm.StatusLabel.Caption := Status;
  WizardForm.Refresh;
  LogFile := ExpandConstant('{app}\instalacao\') + LogName;
  Result := Exec(ExpandConstant('{cmd}'),
    '/C ""' + ExpandConstant('{app}\python\python.exe') + '" ' + Params +
    ' > "' + LogFile + '" 2>&1"',
    ExpandConstant('{app}'), SW_HIDE, ewWaitUntilTerminated, Code) and (Code = 0);
  if not Result then
  begin
    Failed := True;
    MsgBox(Status + #13#10#13#10 + 'Essa etapa falhou. O registro está em:' + #13#10 +
           LogFile + #13#10#13#10 + Hint, mbError, MB_OK);
  end;
end;

procedure WriteConfiguration;
var
  Dir, Models: String;
  Lines: TArrayOfString;
begin
  Dir := ExpandConstant('{localappdata}\Leitura de Medidores');
  Models := ExpandConstant('{app}\modelos\');
  ForceDirectories(Dir);
  ForceDirectories(OutputPage.Values[0]);
  SetArrayLength(Lines, 5);
  Lines[0] := '# Gravado pelo instalador do NeoVision; reinstale para mudar.';
  Lines[1] := 'METER_READER_OUTPUT_DIR=' + OutputPage.Values[0];
  Lines[2] := 'METER_READER_TRIAGE_ARTIFACT=' + Models + 'triagem_c4.pt';
  Lines[3] := 'METER_READER_DETECTOR_ARTIFACT=' + Models + 'detector_s1.pt';
  Lines[4] := 'METER_READER_READER_ARTIFACT=' + Models + 'leitor_l2-12.pt';
  SaveStringsToUTF8File(Dir + '\configuracao.env', Lines, False);
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  Kind: String;
begin
  if CurStep <> ssPostInstall then
    Exit;
  Kind := TorchVariant;
  if not RunPython('Baixando o PyTorch (' + Kind + '). Pode levar vários minutos...',
      '-m pip install --no-deps --require-hashes --no-cache-dir --disable-pip-version-check ' +
      '--no-warn-script-location --index-url {#TORCH_INDEX}' + Kind +
      ' -r "' + ExpandConstant('{app}\instalacao\requisitos-torch-') + Kind + '.txt"',
      'pip_torch.log',
      'Verifique a conexão com a internet e execute o instalador de novo.') then
    Exit;
  WriteConfiguration;
  RunPython('Ajustando o desempenho a este computador. Pode levar alguns minutos...',
    '-m meter_reader.cli calibrar', 'calibracao.log',
    'Execute o instalador de novo. Se o erro continuar, envie esse arquivo ao suporte ' +
    'do NeoVision.');
end;

# Manual de uso do NeoVision

O NeoVision lê as fotos das rotinas de leitura de consumo e confere, para cada foto, o
número do medidor e a leitura anotados em campo no arquivo BaseExtracao. Ele aprova
sozinho o que confere, separa o que precisa de um olhar humano e rejeita o que não
permite leitura. Tudo acontece neste computador: nenhuma foto é enviada para fora dele.

## 1. Abrir o programa

Clique no atalho **NeoVision**, no menu Iniciar ou na área de trabalho. A janela mostra:

- os botões **Analisar fotos** e **Auditar**, sempre visíveis;
- o botão **Iniciar verificação manual pendente (N)**, quando há fotos esperando
  conferência em algum lote;
- o espaço do resultado da última análise.

## 2. Analisar um lote

1. Clique em **Analisar fotos**.
2. Escolha a **pasta das fotos** do lote e clique em **OK**. São lidas as fotos `.jpg`,
   `.jpeg` e `.png` da própria pasta (as subpastas não entram).
3. Escolha o arquivo **BaseExtracao_DDMMAAAA_Dia.csv** do lote e clique em **Carregar**.
   O arquivo é conferido na hora; se tiver uma linha inválida, a mensagem indica qual.
4. **Planilha de Parâmetros (opcional):**
   - **Carregar:** escolha a planilha; se ela tiver problemas, a lista aparece, com as
     opções **Corrigir e carregar novamente** ou **Seguir sem Parâmetros**;
   - **Pular:** analisa sem os Parâmetros;
   - **Baixar modelo da planilha:** salva um modelo vazio, com as instruções (seção 8).
5. Se o lote **já foi processado antes**, o programa pergunta se deve processar as fotos
   que estão na pasta. **Continuar** processa só essas fotos e substitui os resultados
   delas; os demais resultados do lote são mantidos.
6. O processamento roda com barra de progresso e estimativa de tempo. A janela
   continua respondendo, e **Cancelar** interrompe sem gravar nada.

Na primeira análise feita neste computador, o programa pode medir o desempenho antes de
começar ("só na primeira vez"). Isso leva alguns minutos e não se repete.

## 3. Resultado

Ao terminar, a janela mostra:

- **Imagens lidas** e o resumo, com quantidade e percentual de aprovadas, a verificar,
  rejeitadas (por motivo) e não processadas, num gráfico de rosca;
- **Barreira de segurança:** "ativa" (com o nome da planilha de Parâmetros) ou
  "desativada";
- **Perfil do hardware:** como o computador foi usado e o tempo por imagem;
- os endereços da pasta do lote e da planilha de controle (clique para abrir) e o botão
  **Abrir a planilha de controle**.

## 4. Pastas e planilha do lote

Cada lote ganha uma pasta `DDMMAAAA` (a data do BaseExtracao) dentro da pasta das
imagens processadas:

| Pasta | O que tem | O que fazer |
| --- | --- | --- |
| `Aprovadas` | Fotos em que o número do medidor e a leitura conferem com o BaseExtracao | Nada; podem ser auditadas (seção 6) |
| `Verificar` | Fotos que precisam de conferência humana; o motivo está na planilha | Conferir pelo painel (seção 5) |
| `Rejeitadas\Baixa qualidade` | Fotos sem leitura possível | Nada, ou pedir nova foto |
| `Rejeitadas\Outros` | Fotos que não são de medidor | Nada |
| `Rejeitadas\Múltiplos` | Fotos com mais de um medidor | Nada, ou pedir nova foto |
| `Rejeitadas\Corrompidas` | Arquivos que não abrem ou imagens vazias | Nada |
| `Rejeitadas\Não listada` | Fotos sem linha no BaseExtracao | Conferir a origem da foto |
| `Rejeitadas\Função incorreta` | Fotos em que o visor mostra outra função, decididas na conferência | Nada, ou pedir nova foto |
| `Arquivos do sistema` | Cópia do BaseExtracao, detecções, rascunhos e histórico do lote | **Não mexer** |

A planilha `Controle_DDMMAAAA.xlsx` tem uma linha por foto, com o tipo do medidor, o
número, a função, a leitura, o status, o motivo e a revisão humana, e a aba
**Execução**, com uma linha por processamento. As fotos com status "Não processada"
(medidor fora da planilha de Parâmetros) ficam na pasta de origem.

**Cuidados:**

- não mova nem renomeie fotos à mão dentro da pasta do lote: o programa mantém a planilha,
  as pastas e o histórico sempre coerentes;
- se a planilha estiver aberta no Excel na hora de gravar, o programa pede para fechá-la
  e grava em seguida; nada se perde.

## 5. Verificação manual

Clique em **Iniciar verificação manual pendente (N)**. O painel mostra, uma por vez, as
fotos com status "Necessita de verificação" de todos os lotes.

- **Lado esquerdo:** a foto, com molduras nos campos (amarela no visor ciclométrico, azul
  no visor digital, verde no número do medidor), e as ferramentas de imagem (seção 7).
- **Lado direito:** o motivo, e um bloco para o **consumo** e outro para o **número do
  medidor**. Cada bloco mostra o recorte ampliado, o valor detectado (que pode ser
  corrigido), o valor anotado no BaseExtracao e o botão **Indefinido**. Nos digitais, o
  bloco do consumo mostra também a função lida e o botão **Função da imagem não é
  consumo**.

Para cada foto:

1. confira e, se preciso, corrija os valores;
2. use **Indefinido** num campo que não dá para ler (a foto vai para Baixa qualidade, e
   o outro campo é mantido), ou **Função da imagem não é consumo** quando o visor mostra
   outra função (a foto vai para Função incorreta);
3. clique em **Validar** para passar à próxima.

As conferências ficam num rascunho: quem sair sem salvar continua depois de onde parou.
**Salvar e encerrar** grava tudo de uma vez, depois de uma confirmação, e move as fotos
validadas. **Sair** pergunta o que fazer quando há conferências não salvas.

## 6. Auditoria

**Auditar** abre o mesmo painel sobre as fotos aprovadas de um lote, para conferir o
trabalho automático. A fila começa pelas aprovações de **menor confiança**, que são as
mais críticas; depois vêm as aprovadas numa verificação manual e, por último, as já
auditadas, que podem ser auditadas de novo.

Validar sem mudar nada registra "Auditada - confirmada"; com uma correção, "Auditada -
corrigida". Nos dois casos a foto continua em Aprovadas. **Indefinido** e **Função da
imagem não é consumo** funcionam como na verificação.

A fila ordenada serve para conferir primeiro as fotos mais críticas; ela não mede a
taxa de erro do lote.

## 7. Ferramentas de imagem e teclas de atalho

Os ajustes valem só para a exibição: a foto nunca é alterada.

| Ação | Como |
| --- | --- |
| Zoom | Roda do mouse |
| Mover a foto (pan) | Arrastar com o mouse |
| Trocar o realce (Original, Autocontraste, Equalização adaptativa, Negativo) | Espaço |
| Voltar zoom, pan e realce ao original | R (Reset da imagem) |
| Ligar e desligar as molduras | Caps Lock |
| Próximo campo; no último, Validar | Enter ou Tab |
| Avançar | Seta direita |
| Voltar | Seta esquerda, ou Backspace fora de um campo |
| Sair do campo; fora dele, Sair do painel | Esc |

O botão **Ajuda** do painel lista as teclas.

## 8. Planilha de Parâmetros

A planilha de Parâmetros é a última barreira antes da aprovação. Ela só tira fotos do
caminho da aprovação, nunca aprova uma foto. Baixe o modelo pelo botão **Baixar modelo
da planilha** e preencha uma linha por medidor, sem células em branco:

| Coluna | Conteúdo |
| --- | --- |
| Número do medidor | Letras e dígitos, sem espaços, em célula de **texto** (o modelo já vem assim; uma célula numérica é recusada, porque o Excel apaga os zeros à esquerda) |
| Criticidade | "A" (grandes consumidores) ou "B" |
| Última leitura | Número |
| Leitura máxima esperada | Número, maior ou igual à última leitura |

Com a planilha:

- medidor fora dela: a foto fica com status "Não processada", na pasta de origem;
- criticidade "A": a foto vai para Verificar ("Cliente de alta criticidade");
- leitura menor que a última ou maior que a máxima esperada: a foto vai para Verificar
  ("Leitura fora dos Parâmetros").

## 9. Dúvidas frequentes

- **Posso processar o mesmo lote de novo?** Sim. Coloque na pasta de origem as fotos que
  quer processar de novo; os resultados delas são substituídos, e os demais, mantidos.
- **A primeira análise demorou mais.** Na primeira vez o programa mede o desempenho do
  computador. Das próximas vezes, começa direto.
- **Onde fica a pasta das imagens processadas?** É a escolhida na instalação; o endereço
  aparece no resultado de cada análise.
- **O programa não abre.** Veja o [manual de instalação](manual_instalacao.md), seção 5.

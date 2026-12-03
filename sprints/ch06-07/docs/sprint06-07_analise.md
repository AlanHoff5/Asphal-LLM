# Sprint 6 e 7: Fine-Tuning para Tarefas Específicas

## 1. Objetivo e contexto

A Sprint 5 terminou com um resultado que à primeira vista parecia frustrante. O
modelo treinou, a perda de validação caiu de 10,981 para 6,452 ao longo de dez
épocas, e mesmo assim o texto gerado continuava pobre. Olhando as curvas com
mais cuidado o motivo ficou evidente: a melhor validação aconteceu já na época
5, com 6,087, e a partir dali só piorou, enquanto a perda de treino despencava
para 0,420. O modelo não estava aprendendo inglês. Estava decorando *The
Verdict*. São 5.145 tokens de texto contra 163 milhões de parâmetros, uma
desproporção que nenhuma escolha de hiperparâmetro resolve.

Os capítulos 6 e 7 desfazem esse impasse, e a solução tem menos a ver com
técnica do que com economia. Ninguém treina um modelo de linguagem do zero para
cada tarefa. Treina-se uma vez, caro e genérico, e depois adapta-se muitas
vezes, barato e específico. O pré-treino do GPT-2 consumiu 1,5 bilhão de tokens
e um orçamento de computação que nenhum de nós tem. O ajuste para uma tarefa
concreta roda em minutos numa GTX 1650.

```text
Sprint 5   Texto cru → prever o próximo token → GPT treinado do zero
           5.145 tokens de The Verdict · overfitting a partir da época 5
                            ↓
           (abandona-se o treino do zero; aproveita-se o que já existe)
                            ↓
Sprint 6   Pesos oficiais do GPT-2 small · 1,5 B tokens · 163 M parâmetros
                            ↓
              ┌─────────────┴─────────────┐
              ↓                           ↓
      Cap. 6 · Classificação       Cap. 7 · Instruções
      troca a cabeça de saída      mantém a cabeça original
      decide entre rótulos         aprende a obedecer comandos
```

Essa bifurcação é o ponto central da sprint. As duas tarefas partem do mesmo
modelo e do mesmo checkpoint, mas pedem coisas opostas dele. Na classificação o
modelo deixa de gerar texto: altera-se a arquitetura na saída e congela-se quase
tudo o que vem antes. No ajuste por instruções a arquitetura permanece intacta e
o que muda é o comportamento, com todos os parâmetros sendo revisados para que o
modelo entenda que um pedido deve ser atendido e não continuado.

Quanto à organização do código, nada do que foi feito nas sprints anteriores
precisou ser alterado. O pacote `src/finetuning/` apenas acrescenta, consumindo
o `GPTModel` da Sprint 4, a atenção da Sprint 3 e o tokenizador da Sprint 2
exatamente como estavam.

## 2. Entregável 2: carregamento de pesos pré-treinados

### 2.1 Duas arquiteturas iguais com nomes diferentes

O `GPTModel` construído na Sprint 4 é estruturalmente o mesmo GPT-2 small da
OpenAI: 12 blocos, 12 cabeças de atenção, embeddings de 768 dimensões. Os pesos
deveriam encaixar diretamente, mas não encaixam, porque cada implementação
batizou seus tensores à sua maneira e o PyTorch identifica parâmetros por nome,
não por posição.

Carregar os pesos oficiais não é chamar `load_state_dict` e pronto. É escrever
uma tradução, tensor a tensor, entre dois vocabulários:

```text
GPT-2 HuggingFace                         GPTModel (Sprint 4)
──────────────────────                    ────────────────────────────────────
wte.weight              ───────────────→  embeddings.token_embedding.weight
wpe.weight              ───────────────→  embeddings.position_embedding.weight
h.N.ln_1.weight/bias    ───────────────→  trf_blocks.N.norm1.scale/shift
h.N.ln_2.weight/bias    ───────────────→  trf_blocks.N.norm2.scale/shift
h.N.attn.c_attn.weight  ──.T + fatiar──→  trf_blocks.N.att.W_query/W_key/W_value
h.N.attn.c_proj.weight  ──.T───────────→  trf_blocks.N.att.out_proj.weight
h.N.mlp.c_fc.weight     ──.T───────────→  trf_blocks.N.ff.layers.0.weight
h.N.mlp.c_proj.weight   ──.T───────────→  trf_blocks.N.ff.layers.2.weight
ln_f.weight/bias        ───────────────→  final_norm.scale/shift
                                          148 tensores ao todo
```

Um detalhe de configuração precede tudo isso. O `GPT_CONFIG_124M` do projeto
define `qkv_bias: False`, que é o padrão moderno, mas o GPT-2 de 2019 foi
treinado com viés nas projeções Query, Key e Value. O script sobrescreve a
configuração antes de instanciar o modelo, porque sem esses parâmetros não
haveria onde colocar os valores vindos do arquivo oficial.

### 2.2 A transposta, e por que ela é perigosa

As quatro linhas marcadas com `.T` escondem a parte mais traiçoeira do capítulo.
O GPT-2 original foi escrito com camadas `Conv1D`, que guardam os pesos no
formato `(entrada, saída)`. O `nn.Linear` do PyTorch guarda `(saída, entrada)`,
ou seja, a matriz transposta. Copiar sem inverter produz um modelo errado.

O que torna isso perigoso é que em boa parte das camadas do GPT-2 a entrada e a
saída têm a mesma dimensão, de modo que a matriz é quadrada. Uma cópia sem
transposta não levanta exceção nenhuma. O shape confere, o carregamento termina
com sucesso, e o resultado é um modelo com os pesos embaralhados gerando texto
ruim, sem nenhuma pista de onde está o problema.

### 2.3 O tensor `c_attn` e a ordem Q, K, V

O HuggingFace não guarda Query, Key e Value separados. Guarda os três empilhados
num único tensor, por eficiência, já que uma multiplicação de matriz grande é
mais rápida que três pequenas. Nosso `MultiHeadAttention`, escrito na Sprint 3,
tem as três projeções como camadas distintas, então é preciso desempilhar:

```text
c_attn.weight        (768, 2304)     ← Conv1D: (entrada, saída)
      ↓  .T
                     (2304, 768)     ← nn.Linear: (saída, entrada)
      ↓  fatiar em três blocos de 768 linhas
   [   0 :  768]  →  W_query         (768, 768)
   [ 768 : 1536]  →  W_key           (768, 768)
   [1536 : 2304]  →  W_value         (768, 768)
```

A ordem não é escolha nossa, é a convenção do GPT-2. Inverter Key e Value
geraria um modelo que calcula atenção com os papéis trocados: tecnicamente
funcional, semanticamente destruído, e de novo sem erro algum no console.

### 2.4 Verificar em vez de confiar

Diante de dois modos de falha silenciosos, julgar o carregamento pela aparência
do texto gerado seria arriscado. A função `verificar_mapeamento` compara seis
tensores representativos, um de cada tipo de camada, usando `torch.allclose` com
tolerância de 1e-5. Resultado obtido:

```
✓ OK  token embedding
✓ OK  positional embedding
✓ OK  bloco 0 - norm1 scale
✓ OK  bloco 0 - W_query weight
✓ OK  bloco 0 - ff layers.0 weight
✓ OK  final_norm scale
Resultado: TODOS OK ✓
```

A escolha dos seis não é aleatória. Cobre um embedding de token, um de posição,
uma LayerNorm, uma fatia do `c_attn` (que testa transposta e fatiamento ao mesmo
tempo), uma camada da FeedForward e a normalização final. Se algum dos quatro
mecanismos de tradução estivesse errado, pelo menos uma dessas verificações
falharia.

### 2.5 O resultado

Com o mesmo prompt, a mesma seed e os mesmos parâmetros de geração (30 tokens
novos, temperatura 1,0, top-k 50), a diferença entre antes e depois é grande.

Antes, com pesos aleatórios:

> Every effort moves you 1862 Ain twelve patriarch raidsshineinse accessory
> jelly Ridley bottom relentlesslyachiimmigrant...

Depois, com os pesos do GPT-2:

> Every effort moves you for the good that it already did, and it will do some
> good." The team's chief scientist, Dr. David Stiec,

Convém insistir num ponto que passa batido com facilidade: nenhum treinamento
aconteceu entre as duas gerações. Não houve época, nem gradiente, nem
otimizador. O código é idêntico, a arquitetura é idêntica, o procedimento de
amostragem é idêntico. A única coisa que mudou foram os valores numéricos dentro
dos 163 milhões de parâmetros.

Isso esclarece o papel da arquitetura. Aquilo que construímos ao longo de quatro
sprints é o recipiente: define como a informação flui, mas não contém informação
nenhuma. O conhecimento linguístico mora nos pesos, e eles são o produto caro do
pré-treino.

O checkpoint resultante fica em `data/gpt2_pretrained.pth` e ocupa 670 MB.
Vale notar a composição desse número, porque ela não é óbvia:

```text
163.037.184 parâmetros × 4 bytes    =  621,9 MiB
12 máscaras causais 1024×1024 fp32  =   48,0 MiB
                                       ─────────
                                        669,9 MiB
```

As máscaras são constantes, recriadas de forma idêntica pelo construtor a cada
instanciação, e estão salvas em ponto flutuante quando um booleano bastaria.
Sete por cento do arquivo é redundância.

## 3. Entregável 3: fine-tuning para classificação

### 3.1 Preparação dos dados

O conjunto é o SMS Spam Collection, com 5.574 mensagens rotuladas. O
desbalanceamento é severo: 4.825 mensagens legítimas contra 747 spam, ou seja,
87% de uma classe só. Treinar direto nisso ensinaria o modelo a responder sempre
"ham" e acertar quase nove em dez vezes sem aprender nada.

A solução adotada foi o undersample da classe majoritária, reduzindo o conjunto
a 747 exemplos de cada lado:

```text
5.574 mensagens        4.825 ham  +  747 spam
        ↓  undersample da maioria
1.494 mensagens          747 ham  +  747 spam
        ↓  embaralhar
        ↓  dividir 70 / 10 / 20
treino     1.045   (529 spam, 516 ham)
validação    150   ( 73 spam,  77 ham)
teste        299   (145 spam, 154 ham)
```

O embaralhamento antes da divisão parece detalhe e não é. A seção 7 descreve o
que acontecia sem ele.

Cada mensagem é tokenizada com o BPE do GPT-2 e truncada ou preenchida até 128
tokens, usando o token 50256 (`<|endoftext|>`) como preenchimento. O limite de
128 foi escolhido por memória: mensagens de SMS raramente passam disso, e o
custo da atenção cresce com o quadrado do comprimento.

### 3.2 A troca da cabeça de saída

O `GPTModel` termina numa camada `Linear(768 → 50.257)`, que produz uma
pontuação para cada token do vocabulário. Para classificar spam isso não serve.
O `GPTClassifier` envolve o modelo e substitui essa saída por uma
`Linear(768 → 2)`:

```text
input_ids  (batch, 128)
    ↓
embeddings + posicionais
    ↓
12 blocos Transformer          ← pesos do GPT-2, blocos 0 a 10 congelados
    ↓
final_norm
    ↓
(batch, 128, 768)
    ↓  pega apenas a posição do ÚLTIMO token
(batch, 768)
    ↓
classification_head  Linear(768 → 2)
    ↓
(batch, 2)   logits de ham e spam
```

A escolha do último token merece explicação, porque é a decisão conceitualmente
mais importante do capítulo. O modelo produz um vetor de 768 dimensões para cada
posição da sequência, e seria preciso escolher qual delas representa a mensagem
inteira. A resposta vem da atenção causal implementada na Sprint 3: cada token
enxerga apenas os anteriores. O primeiro token viu só a si mesmo; o último viu
tudo. A representação do último token é, portanto, a única que acumula a
mensagem completa.

### 3.3 Congelamento de parâmetros

Treinar os 163 milhões de parâmetros seria possível e indesejável. As camadas
iniciais do GPT-2 aprenderam estruturas genéricas da língua que servem tanto
para spam quanto para qualquer outra coisa. Só as camadas finais precisam se
especializar.

A configuração adotada deixa treináveis apenas o último bloco Transformer, a
normalização final e a cabeça nova:

```text
Parâmetros treináveis :   7.090.946   (4,3% do total)
Parâmetros congelados : 155.947.776
```

Os 7 milhões vêm quase todos do bloco 11, que sozinho tem 7.087.872 parâmetros.
A `final_norm` contribui com 1.536 e a cabeça de classificação com apenas 1.538.

Além de economizar memória, o congelamento protege contra *catastrophic
forgetting*: ajustar todos os pesos com 1.045 exemplos sobrescreveria
conhecimento adquirido em 1,5 bilhão de tokens.

### 3.4 Resultado obtido

Treinamento com AdamW, taxa de aprendizado 5e-5, lotes de 8, cinco épocas, 131
lotes por época, 655 passos no total. Tempo de execução: 6 minutos e 27 segundos
numa GTX 1650.

```text
passo   perda treino   perda val   acurácia treino   acurácia val
   50       0,773        0,704          0,500           0,513
  100       0,746        0,660          0,500           0,513
  150       0,664        0,592          0,625           0,820
  200       0,511        0,494          0,875           0,913
  250       0,375        0,296          1,000           0,927
  350       0,014        0,123          1,000           0,960
  500       0,005        0,083          1,000           0,980
  650       0,006        0,082          1,000           0,980
```

A curva tem dois comportamentos distintos e vale comentar ambos.

Nos primeiros 100 passos, a acurácia não sai do lugar. A perda começa em 0,773,
muito próxima de ln(2) = 0,693, que é o valor de quem chuta entre duas classes.
A cabeça de classificação acabou de nascer com pesos aleatórios e precisa de
algum tempo até que seus gradientes apontem para uma direção útil. Só a partir
do passo 150 o aprendizado dispara.

A partir da época 3 a acurácia de treino trava em 1,000 enquanto a validação
oscila entre 0,953 e 0,980. O modelo memorizou o conjunto de treino e as duas
épocas finais não acrescentaram nada mensurável. Três épocas teriam produzido o
mesmo resultado pela metade do tempo.

## 4. Entregável 4: avaliação do classificador

### 4.1 Antes e depois

```text
                      antes      depois
acurácia treino       0,494      0,980
acurácia validação    0,513      0,980
acurácia teste        0,515      0,977
```

A linha de base em torno de 0,50 é exatamente o esperado e serve de verificação
de sanidade: com a cabeça de classificação ainda aleatória, o modelo distribui
as duas classes ao acaso. Se esse número tivesse vindo muito acima de 0,55,
haveria algo errado na divisão dos dados.

### 4.2 Por que acurácia não basta

O enunciado permite outras métricas, e aqui elas são necessárias, não
decorativas. O conjunto original tem 87% de mensagens legítimas. Um classificador
que respondesse "ham" para tudo alcançaria 87% de acurácia sem detectar um único
spam. O balanceamento atenua o problema no nosso caso, mas a lição permanece:
acurácia isolada esconde comportamento degenerado.

```text
Precisão  = VP / (VP + FP)   dos que marquei como spam, quantos eram
Revocação = VP / (VP + FN)   dos spams existentes, quantos encontrei
F1        = média harmônica das duas
```

Resultado no conjunto de teste:

```text
Precisão  : 0,960
Revocação : 0,993
F1-score  : 0,976

Matriz de confusão
                     previsto spam   previsto ham
  real spam (145)         144              1
  real ham  (154)           6            148
```

Os números são internamente consistentes: 144 + 1 = 145 spams reais, 6 + 148 =
154 hams reais, e (144 + 148) / 299 = 0,977, que é a acurácia relatada.

### 4.3 O modelo erra para o lado desconfortável

A assimetria entre os dois tipos de erro é o achado mais interessante da
avaliação. São 6 falsos positivos contra 1 falso negativo: o modelo prefere
marcar mensagem legítima como spam a deixar spam passar.

Num filtro de e-mail real essa é a troca menos desejável. Um spam na caixa de
entrada é um incômodo; uma mensagem importante na pasta de lixo pode ser um
prejuízo. A revocação de 0,993 é excelente, mas foi comprada com uma precisão de
0,960.

O ajuste não exige retreinar. Basta mover o limiar de decisão: em vez de
escolher a classe de maior logit, exigir que a probabilidade de spam ultrapasse,
digamos, 0,7. Isso reduziria os falsos positivos ao custo de deixar passar mais
spam, e a escolha do ponto depende de qual erro custa mais na aplicação.

## 5. Entregável 5: fine-tuning para seguir instruções

### 5.1 O problema

Um GPT-2 pré-treinado sabe continuar texto. Não sabe que um pedido deve ser
atendido. Essa diferença fica clara na geração feita antes do ajuste, com a
instrução "Evaluate the following phrase by transforming it into the spelling
given" e a entrada "freind --> friend":

> freind --> friend
>
> ### Message:
>
> friend --> friend
>
> ### Example:
>
> freind = ( freind ) . parse ( / < input type=text name=friend > ) ;

O modelo reconheceu o formato do documento e passou a inventar mais seções dele,
inclusive código. É um comportamento coerente com o que ele viu na web, onde
texto segue texto. A noção de que existe uma solicitação a cumprir simplesmente
não está lá.

### 5.2 O formato Alpaca

Cada exemplo tem instrução, entrada opcional e resposta, montados num molde
fixo:

```text
Below is an instruction that describes a task, paired with an input
that provides further context. Write a response that appropriately
completes the request.

### Instruction:
{instrução}

### Input:
{entrada}            ← omitido quando vazio, junto com o cabeçalho

### Response:
{resposta}           ← a única parte que o modelo aprende a produzir
```

Os marcadores `###` dão ao modelo uma âncora estrutural: depois de
`### Response:` vem o que ele precisa gerar.

### 5.3 Mascaramento do prompt

O modelo recebe o prompt pronto na hora da inferência, então aprender a
reproduzi-lo seria desperdiçar capacidade. Apenas a resposta carrega informação
nova. As posições do prompt recebem o alvo `-100`, valor que o `cross_entropy`
do PyTorch ignora automaticamente.

A contagem exige cuidado, porque os alvos são deslocados uma posição:

```text
posição   entrada    alvo        aprende?
   0         a         b         não, b é do prompt
   1         b         c         SIM, c é o 1º token da resposta
   2         c         d         sim
```

Com um prompt de dois tokens, apenas uma posição deve ser mascarada. A regra é
`len(prompt) - 1`, não `len(prompt)`. A seção 7 descreve o erro que cometemos
aqui.

### 5.4 Padding dinâmico

As sequências de um lote têm comprimentos diferentes e o tensor precisa ser
retangular. Preencher tudo até o maior exemplo do conjunto desperdiçaria memória;
a `collate_instrucoes` preenche até o maior exemplo do lote. As posições de
preenchimento recebem 50256 na entrada e `-100` no alvo, pelo mesmo motivo do
mascaramento.

### 5.5 Resultado obtido

Configuração: 1.100 exemplos, divididos em 935 de treino e 165 de validação,
AdamW com taxa 5e-5, lotes de 2, comprimento máximo 256, duas épocas, 936 passos.
Tempo: 4 minutos e 43 segundos. Todos os 163 milhões de parâmetros treináveis.

```text
passo   perda treino   perda val          época
   50       2,463         1,927             1
  150       1,001         1,861             1
  250       1,026         1,747             1
  350       1,130         1,704             1
  450       1,066         1,665             1
  550       1,075         1,555             2
  600       0,479         1,522             2
  700       0,983         1,545             2
  800       0,955         1,504             2
  900       0,966         1,622             2
```

A perda de validação caiu de 1,927 para um mínimo de 1,504, uma redução de 22%.
A queda se concentra na primeira época, que leva a validação de 1,927 a 1,665.
Na segunda época o valor oscila entre 1,504 e 1,622 sem tendência clara. Uma
época teria capturado quase todo o ganho.

A perda de treino é muito ruidosa, variando de 0,288 a 2,463 entre passos
vizinhos. Isso é consequência direta do lote de tamanho 2: com apenas dois
exemplos por passo, a estimativa do gradiente tem variância alta. O lote pequeno
foi imposto pelo limite de memória, discutido na seção 8.

Depois do ajuste, a mesma instrução produz:

> The spelling of the correct spelling is incorrect. The correct spelling is:
> freind. The correct spelling is: friend.

E em outro exemplo:

> Instrução: What is the contraction for "will not"?
> Gerado: The contraction for "will not" is "will not." The contraction for
> "will not" is "won't."

A mudança de comportamento é inequívoca. O modelo não produz mais cabeçalhos de
documento nem código: ele responde, no registro certo, sobre o assunto certo, e
no segundo exemplo chega à resposta correta.

O defeito também é inequívoco. O modelo entra em laço, repetindo a mesma
estrutura com pequenas variações até esgotar o limite de tokens. Três fatores
explicam isso. O GPT-2 small tem capacidade limitada. Duas épocas sobre 935
exemplos é pouco. E a geração não aplica penalidade de repetição, recurso que
reduz a probabilidade de tokens já emitidos.

Vale registrar o que foi e o que não foi alcançado. O capítulo 7 tem dois
objetivos: ensinar o **formato** da resposta e melhorar o **conteúdo** dela. O
formato foi aprendido de maneira clara. O conteúdo melhorou parcialmente, com
respostas na direção certa mas imprecisas e repetitivas.

## 6. Integração com as sprints anteriores

Nenhum módulo anterior foi modificado. O pacote `src/finetuning/` consome o que
já existia:

```text
Sprint 2   tiktoken, Dataset, DataLoader   →  SpamDataset, InstructionDataset
Sprint 3   MultiHeadAttention              →  usada dentro de cada bloco
Sprint 4   GPTModel, generate              →  base dos dois ajustes
Sprint 5   laço de treino, cross_entropy   →  treinar_classificador, treinar_instrucoes
Sprint 6   pesos oficiais do GPT-2         →  ponto de partida de tudo
```

A única alteração em código antigo foi o acréscimo de um apelido em
`src/training/dispositivo.py`, descrito na seção seguinte, e que não muda
comportamento nenhum.

## 7. Dificuldades encontradas e correções

Os três scripts do capítulo foram escritos antes de serem executados, e a
primeira execução revelou sete defeitos. Vale registrá-los porque o padrão que
eles formam diz algo sobre o processo.

**1. Função inexistente.** Os scripts importavam `get_device` de
`src/training/dispositivo.py`, onde a função se chama `escolher_dispositivo`.
Corrigido com um apelido no fim do módulo, que resolveu também o notebook do
capítulo 5.

**2. Prefixo ausente no state_dict.** O mapeamento esperava chaves com prefixo
`transformer.`, que pertencem ao `GPT2LMHeadModel`, mas o código carregava com
`GPT2Model`, cujas chaves não têm prefixo. Corrigido normalizando as chaves
antes do mapeamento.

**3. Nome de atributo errado.** O mapeamento escrevia em
`embeddings.positional_embedding.weight`; o atributo real é
`position_embedding`.

**4. Tensores em dispositivos diferentes.** A verificação comparava um tensor na
GPU com outro na CPU. O `copy_` aceita essa diferença e transfere sozinho, mas o
`torch.allclose` não.

**5. Forward do classificador.** O `GPTClassifier` chamava `self.gpt(input_ids)`,
que atravessa a `out_head` e devolve 50.257 dimensões, enquanto a
`classification_head` espera 768. Corrigido percorrendo os submódulos até a
`final_norm`.

**6. Divisão sem embaralhamento.** Este foi o mais grave. A função
`balancear_classes` devolvia `spam[:n] + ham[:n]`, com todos os spams primeiro, e
a divisão seguinte cortava a lista em fatias sequenciais:

```text
lista balanceada:   [ 747 spam ][ 747 ham ]
treino [0:1045]  →  747 spam + 298 ham
val    [1045:1195] →   0 spam + 150 ham
teste  [1195:1494] →   0 spam + 299 ham
```

O conjunto de teste não tinha um único spam. O `shuffle=True` do DataLoader não
corrige isso, porque atua dentro do treino e depois da divisão.

O que torna este caso diferente dos cinco anteriores é que ele **não gera erro**.
O script roda até o fim e produz uma tabela de resultados plausível: acurácia
próxima de 100%, obtida por um modelo que responde "ham" para tudo, e F1 igual a
zero. Os cinco primeiros defeitos interrompiam a execução e por isso eram
impossíveis de ignorar. Este seria publicado.

**7. Erro de um índice no mascaramento.** O código mascarava `len(prompt)`
posições em vez de `len(prompt) - 1`, apagando o alvo do primeiro token da
resposta. O modelo nunca recebia gradiente para a palavra que inicia a resposta.

O padrão é claro: cinco dos sete são erros de nome ou de índice, não de
raciocínio. O código estava conceitualmente correto desde o início. Em Python
esse tipo de defeito só aparece em tempo de execução, e os módulos tinham sido
escritos sem execução.

## 8. Limitações e trabalhos futuros

### 8.1 Memória: o modelo é a menor parte do custo

O ajuste completo do capítulo 7 não coube na GTX 1650 de 4 GB na primeira
tentativa. A conta explica por quê:

```text
pesos                 163 M × 4 bytes  =   652 MB
gradientes            163 M × 4 bytes  =   652 MB
estados do AdamW      163 M × 8 bytes  =  1304 MB
                                          ───────
                                           2,6 GB  antes das ativações
```

O modelo ocupa 652 MB, mas treiná-lo custa quatro vezes isso. O AdamW guarda
duas médias móveis por parâmetro, e cada uma tem o tamanho do modelo inteiro.

Houve ainda um custo que não aparece nessa conta. A implementação padrão do
AdamW no PyTorch usa o modo `foreach`, que processa todos os parâmetros de uma
vez para ganhar velocidade e, ao fazê-lo, aloca uma cópia temporária de todos os
estados: mais 652 MB de pico. Desligar esse modo com `foreach=False` troca
velocidade por memória e foi o que permitiu a execução.

A configuração final usou lote 2 e comprimento 256, contra os 4 e 512
originalmente previstos. É uma limitação de hardware, não uma escolha
metodológica, e afeta o resultado: lotes pequenos produzem gradientes ruidosos,
como se vê na curva de perda da seção 5.5.

### 8.2 O que faríamos com mais tempo ou mais memória

**Penalidade de repetição na geração.** Resolveria o defeito mais visível das
respostas do capítulo 7 sem treinar nada.

**Limiar de decisão ajustável no classificador.** Corrigiria a assimetria entre
falsos positivos e falsos negativos descrita na seção 4.3.

**Parada antecipada.** A classificação convergiu na época 3 de 5, e as
instruções na primeira de duas. Em ambos os casos metade do tempo de treino não
produziu ganho.

**LoRA como alternativa ao ajuste completo.** Treinar matrizes de baixo posto em
vez dos pesos originais reduziria drasticamente gradientes e estados do
otimizador, que são justamente o gargalo da seção 8.1. Comparar as duas
abordagens com os mesmos dados seria o experimento natural seguinte.

**Weight tying.** O modelo mantém cópias independentes de `wte` e `out_head`,
somando 38,6 milhões de parâmetros duplicados. Amarrá-las reduziria o modelo de
163 para 124 milhões sem perda de qualidade.

**Máscaras fora do checkpoint.** Os 48 MiB de máscaras causais salvas em ponto
flutuante poderiam ser omitidos do `state_dict`, já que o construtor as recria.
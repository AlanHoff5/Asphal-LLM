# Relatório Técnico

## Projeto Asphal-LLM: construção incremental de um Large Language Model

Componente curricular: Inteligência Artificial e Sistemas Inteligentes
Referência: RASCHKA, Sebastian. *Build a Large Language Model (From Scratch)*. Manning.
Repositório: https://github.com/AlanHoff5/Asphal-LLM
Data: 3 de dezembro de 2026

---

## 1. Objetivo e escopo

O projeto implementou, do zero e em Python com PyTorch, os componentes
computacionais de um modelo de linguagem baseado na arquitetura Transformer. A
proposta não era competir com modelos comerciais, e sim compreender como cada
peça funciona por dentro, construindo-as uma a uma ao longo de sete sprints.

O pipeline completo foi percorrido:

```text
Texto cru
   ↓  Sprint 2
Tokenização (BPE) → Token IDs → Embeddings + Positional Embeddings
   ↓  Sprint 3
Multi-Head Attention com máscara causal
   ↓  Sprint 4
Transformer Blocks → arquitetura GPT → geração de texto
   ↓  Sprint 5
Treinamento: cross-entropy, AdamW, avaliação, experimentação
   ↓  Sprint 6 e 7
Pesos pré-treinados → fine-tuning de classificação → fine-tuning de instruções
```

Cada etapa reaproveita as anteriores sem modificá-las. O código é cumulativo: o
`GPTModel` da Sprint 4 usa a atenção da Sprint 3, que consome os embeddings da
Sprint 2, e os ajustes da Sprint 6 operam sobre esse mesmo `GPTModel` sem tocar
em nenhuma linha dele.

## 2. Organização do repositório

```text
Asphal-LLM/
├── src/                    código cumulativo, importável
│   ├── data/               tokenização, dataset, embeddings      (Cap. 2)
│   ├── attention/          self-attention, causal, multi-head    (Cap. 3)
│   ├── model/              LayerNorm, GELU, blocos, GPTModel     (Cap. 4)
│   ├── training/           laço de treino, perdas, gráficos      (Cap. 5)
│   └── finetuning/         pesos pré-treinados, classificador    (Cap. 6-7)
├── sprints/                uma pasta por capítulo
├── appendix/               material extra: PyTorch, agendadores, LoRA
├── data/                   corpora e checkpoints
└── docs/                   glossário consolidado e este relatório
```

A separação entre `src/` e `sprints/` é deliberada. O primeiro guarda o código
que compõe o modelo e é importado por todo o resto; o segundo guarda o percurso
de aprendizagem, com experimentos e documentação por capítulo.

## 3. Sprint 2: representação de texto

Partindo de *The Verdict*, com 20.479 caracteres, um tokenizador por palavras e
pontuação produziu 4.690 tokens e um vocabulário de 1.132 entradas. Essa
implementação serviu para compreender o mecanismo, mas foi substituída pelo BPE
do GPT-2 via `tiktoken`, com 50.257 entradas, usado em todo o restante.

A diferença é instrutiva. O tokenizador por palavras quebra diante de qualquer
termo fora do vocabulário, enquanto o BPE decompõe palavras desconhecidas em
pedaços conhecidos e nunca falha.

Sobre os embeddings, dois pontos ficaram claros. O Token ID é apenas um índice e
não carrega significado: o ID 15496 não é "maior" nem "melhor" que o 40. O
significado aparece no embedding, um vetor treinável onde tokens de sentido
próximo acabam próximos no espaço. E como a atenção processa todas as posições
em paralelo, sem noção de ordem, é preciso somar um embedding posicional, sem o
qual "o cachorro mordeu o homem" e "o homem mordeu o cachorro" seriam
indistinguíveis para o modelo.

## 4. Sprint 3: mecanismos de atenção

A atenção foi construída em quatro estágios: produto escalar sem pesos
treináveis, self-attention com Query, Key e Value, atenção causal com máscara, e
multi-head.

A máscara causal é o ponto central e tem consequência direta em capítulos
posteriores. Ela impede que cada posição enxergue tokens futuros, o que é
obrigatório num modelo que prevê o próximo token: sem isso, o modelo veria a
resposta durante o treino.

Essa restrição é exatamente o que torna possível a classificação do capítulo 6.
Como cada token só vê os anteriores, o último token da sequência é o único que
acumulou a mensagem inteira, e é dele que sai a representação usada para
classificar.

O multi-head divide as 768 dimensões em 12 cabeças de 64, cada uma calculando
atenção independentemente antes da concatenação.

## 5. Sprint 4: arquitetura GPT

```text
Token IDs                                      (2, 4)
   ↓
Token Embedding + Positional Embedding         (2, 4, 768)
   ↓  Dropout
   ↓
┌──────── Transformer Block (×12) ─────────────┐
│  LayerNorm → Multi-Head Attention → Dropout  │
│  + atalho residual                           │
│  LayerNorm → FeedForward → Dropout           │
│  + atalho residual                           │
└──────────────────────────────────────────────┘
   ↓
LayerNorm final                                (2, 4, 768)
   ↓
Camada de saída Linear(768 → 50.257)           (2, 4, 50257)
```

Três decisões de arquitetura merecem registro.

O GPT-2 usa pre-LayerNorm, com a normalização antes de cada subcamada, e não
depois como no Transformer original. Isso estabiliza o treinamento de redes
profundas.

As conexões residuais somam a entrada à saída de cada subcamada, criando um
caminho curto para o gradiente. Sem elas, o gradiente encolhe a cada camada
atravessada e as camadas iniciais praticamente param de aprender.

A FeedForward expande de 768 para 3.072 dimensões, aplica GELU e contrai de
volta. A expansão de quatro vezes dá espaço para computações não lineares que a
atenção sozinha não realiza.

O modelo tem 162.419.712 parâmetros sem viés nas projeções QKV, e 163.037.184
com viés, que é a configuração compatível com os pesos oficiais do GPT-2.

## 6. Sprint 5: treinamento

Antes de qualquer treino, o modelo com pesos aleatórios apresentou perda de
10,794 e perplexidade de 48.726. Esses números não são arbitrários: o logaritmo
natural de 50.257 é 10,825, exatamente a perda de quem escolhe ao acaso entre
50.257 tokens.

Oito configurações foram treinadas sobre 4.608 tokens de treino e 512 de
validação, todas na mesma GTX 1650.

```text
experimento                    parâmetros      lr   épocas   treino   validação
                                                               final       menor
baseline                      162.419.712  0,0004     10      0,420       6,087
taxa alta                     162.419.712  0,0010     10      5,488       6,763
taxa baixa                    162.419.712  0,0001     10      2,900       6,189
30 épocas                     162.419.712  0,0004     30      0,006       6,087
sem regularização             162.419.712  0,0004     10      0,661       6,132
warmup + cosine + clipping    162.419.712  0,0010     10      1,217       6,180
modelo mini                    13.673.984  0,0004     10      5,411       6,445
modelo small                   30.531.584  0,0004     10      4,492       6,274
```

A leitura mais importante não está em nenhuma linha isolada, e sim na coluna da
direita. Todas as configurações convergiram para uma validação entre 6,09 e
6,76. Nenhuma escolha de hiperparâmetro moveu esse teto.

O experimento com 30 épocas é a demonstração mais clara. A perda de treino caiu
para 0,006, memorização quase perfeita, enquanto a validação subiu para 7,297,
pior que a do baseline com 10 épocas.

E o modelo mini fecha o argumento. Com 13,7 milhões de parâmetros, doze vezes
menos que o baseline, a validação ficou em 6,445, a poucos centésimos dos 6,452
do modelo grande. Se um modelo doze vezes menor alcança o mesmo resultado, a
capacidade não é o fator limitante.

O gargalo são os dados: 4.608 tokens de treino contra 162 milhões de parâmetros,
uma desproporção de quatro ordens de grandeza. Esse resultado negativo é o que
justifica os capítulos 6 e 7.

## 7. Sprints 6 e 7: adaptação de um modelo pré-treinado

Os 148 tensores do GPT-2 small foram mapeados um a um. O mapeamento não é
trivial porque as duas implementações usam nomes diferentes, porque o GPT-2
armazena pesos no formato (entrada, saída) do Conv1D contra o (saída, entrada)
do nn.Linear, e porque Query, Key e Value vêm concatenados num tensor que
precisa ser fatiado.

Os dois últimos pontos falham em silêncio: em camadas quadradas, uma cópia sem
transposta não gera erro e produz um modelo com pesos embaralhados. Por isso foi
escrita uma verificação que compara seis tensores representativos com
torch.allclose. Todos passaram.

Nenhum treinamento ocorreu entre a geração incoerente e a fluente. Mudaram
apenas os valores dos pesos.

### Classificação de spam

O GPTClassifier substitui a camada de saída de 50.257 dimensões por uma de duas,
e usa a representação do último token como resumo da mensagem. Os blocos 0 a 10
foram congelados, deixando treináveis 7.090.946 parâmetros, ou 4,3%.

Dados: SMS Spam Collection, balanceado de 5.574 para 1.494 mensagens, divididas
em 1.045 de treino, 150 de validação e 299 de teste.

                          antes     depois
    acurácia de teste     0,515      0,977
    precisão                  -      0,960
    revocação                 -      0,993
    F1-score                  -      0,976

    matriz de confusão (teste)
                         previsto spam   previsto ham
      real spam (145)         144              1
      real ham  (154)           6            148

A assimetria dos erros é o achado mais interessante: 6 falsos positivos contra 1
falso negativo. O modelo prefere marcar mensagem legítima como spam a deixar
spam passar, que num filtro real é a troca menos desejável. O ajuste não exige
retreinar, bastando elevar o limiar de decisão.

### Ajuste por instruções

Aqui a camada de saída permanece e o que muda é o comportamento. São 1.100
exemplos no formato Alpaca. As posições do prompt recebem alvo -100 para que o
modelo aprenda apenas a produzir a resposta, e o preenchimento dos lotes é
dinâmico, até o maior exemplo de cada lote.

A perda de validação caiu de 1,927 para um mínimo de 1,504 em duas épocas, com
quase toda a queda concentrada na primeira.

    antes    freind --> friend
             ### Message:
             #include <math.h>

    depois   The spelling of the correct spelling is incorrect.
             The correct spelling is: friend.

Antes o modelo continuava o documento, inventando seções e código. Depois ele
responde, no registro certo e sobre o assunto certo. O defeito é a repetição em
laço, resultado de um modelo pequeno, duas épocas sobre 935 exemplos e ausência
de penalidade de repetição na geração.

O formato da resposta foi aprendido de maneira inequívoca; o conteúdo melhorou
parcialmente.

## 8. Resultados consolidados

    Sprint   Entrega                         Métrica
       2     Tokenização e embeddings        4.690 tokens, vocabulário 1.132
       3     Multi-Head Attention causal     12 cabeças de 64 dimensões
       4     Arquitetura GPT completa        163.037.184 parâmetros
       5     Treinamento do zero             perda 10,99 -> 6,09 (validação)
      6-7    Pesos pré-treinados             148 tensores, verificação 6/6
             Classificação spam/ham          F1 0,976, acurácia 0,977
             Ajuste por instruções           validação 1,927 -> 1,504

## 9. Limitações

Dados. O corpus de pré-treino tem 5.145 tokens, três ordens de grandeza abaixo
do mínimo razoável. A Sprint 5 demonstrou essa limitação experimentalmente.

Memória. A GTX 1650 tem 4 GB. O ajuste completo dos 163 milhões de parâmetros
exige 2,6 GB apenas para pesos, gradientes e estados do AdamW, antes das
ativações. Foi necessário reduzir o lote de 4 para 2, o comprimento de 512 para
256, e desativar o modo foreach do otimizador, que aloca uma cópia temporária de
todos os estados. Lotes pequenos produzem gradientes ruidosos.

Escala do modelo. O GPT-2 small é pequeno demais para respostas consistentes a
instruções, o que explica a repetição observada.

Avaliação do ajuste por instruções. Foi qualitativa, por inspeção. Uma avaliação
quantitativa exigiria um modelo julgador ou anotação manual.

## 10. Trabalhos futuros

LoRA. Treinar matrizes de baixo posto reduz gradientes e estados do otimizador,
que são o gargalo de memória. O Apêndice E traz a implementação.

Parada antecipada. A classificação convergiu na época 3 de 5 e as instruções na
primeira de duas.

Penalidade de repetição. Resolveria o defeito mais visível das respostas sem
treinar nada.

Weight tying. O modelo mantém cópias independentes da matriz de embeddings e da
camada de saída, somando 38,6 milhões de parâmetros duplicados.

Limiar de decisão no classificador. Corrigiria a assimetria entre falsos
positivos e falsos negativos sem novo treinamento.

## 11. Reprodutibilidade

Ambiente de referência: Python 3.13, PyTorch 2.15, GTX 1650 de 4 GB, Fedora 45.

    git clone https://github.com/AlanHoff5/Asphal-LLM
    cd Asphal-LLM
    python3.13 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    pip install transformers

    python -m pytest -q

    python sprints/ch06-07/experiments/carregar_pesos_pretrained.py
    python sprints/ch06-07/experiments/classificacao.py
    python sprints/ch06-07/experiments/instrucoes.py

Todos os experimentos usam seed fixa. Os resultados numéricos estão versionados
em sprints/chNN/experiments/resultados/ no formato JSON, junto com a
configuração que os produziu, de modo que cada número citado neste relatório
pode ser rastreado até o arquivo que o gerou.

Os conjuntos de dados dos capítulos 6 e 7 estão versionados em data/, o que
dispensa download externo e garante que a execução reproduza exatamente as
divisões relatadas.

## 12. Considerações finais

O pipeline foi percorrido inteiro, do texto cru até um modelo que responde a
instruções, e cada peça foi construída e testada em separado antes de ser
integrada.

Dois resultados merecem destaque por motivos opostos.

O treinamento do zero da Sprint 5 falhou, no sentido de que nenhuma configuração
produziu um modelo útil. Mas a falha foi diagnosticada com precisão e medida com
oito experimentos, e é ela que torna compreensível por que o campo inteiro
trabalha com pré-treino seguido de adaptação. Um resultado negativo bem
documentado ensina mais do que um sucesso acidental.

O carregamento dos pesos oficiais mostrou onde mora o conhecimento de um modelo
de linguagem. A arquitetura construída em quatro sprints é o recipiente: define
como a informação flui e não contém informação nenhuma. Entre o texto incoerente
e o inglês fluente não houve treinamento, nem gradiente, nem mudança de código.
Mudaram apenas 163 milhões de números.

## 13. Referência

RASCHKA, Sebastian. Build a Large Language Model (From Scratch). Shelter
Island: Manning Publications, 2024.

## 11. Reprodutibilidade

Ambiente de referência: Python 3.13, PyTorch 2.15, GTX 1650 de 4 GB, Fedora 45.

    git clone https://github.com/AlanHoff5/Asphal-LLM
    cd Asphal-LLM
    python3.13 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    pip install transformers

    python -m pytest -q

    python sprints/ch06-07/experiments/carregar_pesos_pretrained.py
    python sprints/ch06-07/experiments/classificacao.py
    python sprints/ch06-07/experiments/instrucoes.py

Todos os experimentos usam seed fixa. Os resultados numéricos estão versionados
em sprints/chNN/experiments/resultados/ no formato JSON, junto com a
configuração que os produziu, de modo que cada número citado neste relatório
pode ser rastreado até o arquivo que o gerou.

Os conjuntos de dados dos capítulos 6 e 7 estão versionados em data/, o que
dispensa download externo e garante que a execução reproduza exatamente as
divisões relatadas.

## 12. Considerações finais

O pipeline foi percorrido inteiro, do texto cru até um modelo que responde a
instruções, e cada peça foi construída e testada em separado antes de ser
integrada.

Dois resultados merecem destaque por motivos opostos.

O treinamento do zero da Sprint 5 falhou, no sentido de que nenhuma configuração
produziu um modelo útil. Mas a falha foi diagnosticada com precisão e medida com
oito experimentos, e é ela que torna compreensível por que o campo inteiro
trabalha com pré-treino seguido de adaptação. Um resultado negativo bem
documentado ensina mais do que um sucesso acidental.

O carregamento dos pesos oficiais mostrou onde mora o conhecimento de um modelo
de linguagem. A arquitetura construída em quatro sprints é o recipiente: define
como a informação flui e não contém informação nenhuma. Entre o texto incoerente
e o inglês fluente não houve treinamento, nem gradiente, nem mudança de código.
Mudaram apenas 163 milhões de números.

## 13. Referência

RASCHKA, Sebastian. Build a Large Language Model (From Scratch). Shelter
Island: Manning Publications, 2024.

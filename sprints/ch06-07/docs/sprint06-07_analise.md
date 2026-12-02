# Sprint 6 e 7: Fine-Tuning para Tarefas Específicas

> Documento em construção. Seções 1 e 2 concluídas. As seções 3 a 5 dependem da
> execução dos experimentos de classificação e de instruções.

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
exatamente como estavam. Isso é consequência de o modelo ter sido construído
como peças independentes desde o começo.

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

### 2.2 A transposta, e por que ela é perigosa

As quatro linhas marcadas com `.T` escondem a parte mais traiçoeira do capítulo.
O GPT-2 original foi escrito com camadas `Conv1D`, que guardam os pesos no
formato `(entrada, saída)`. O `nn.Linear` do PyTorch guarda `(saída, entrada)`,
ou seja, a matriz transposta. Copiar sem inverter produz um modelo errado.

O que torna isso perigoso é que em boa parte das camadas do GPT-2 a entrada e a
saída têm a mesma dimensão, de modo que a matriz é quadrada. Uma cópia sem
transposta não levanta exceção nenhuma. O shape confere, o carregamento termina
com sucesso, e o resultado é um modelo com os pesos embaralhados gerando texto
ruim, sem nenhuma pista de onde está o problema. É o tipo de erro que se
encontra por desconfiança e não por mensagem no console, e foi por isso que
escrevemos uma função de verificação explícita, descrita na seção 2.4.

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
tolerância de 1e-5:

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
nenhuma. O conhecimento linguístico mora inteiramente nos pesos, e eles são o
produto caro do pré-treino. O modelo aleatório gera `1862 Ain twelve patriarch`
porque está amostrando de uma distribuição quase uniforme sobre 50.257 tokens. O
pré-treinado produz concordância verbal, pontuação coerente e até o início
plausível de uma reportagem, porque aprendeu a distribuição real da língua.

O checkpoint resultante, com 670 MB, fica em `data/gpt2_pretrained.pth` e é o
ponto de partida dos entregáveis 3 a 5.
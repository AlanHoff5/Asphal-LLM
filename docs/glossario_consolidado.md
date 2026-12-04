# Glossario Tecnico Consolidado

Projeto Asphal-LLM - Inteligencia Artificial e Sistemas Inteligentes

Reune em ordem alfabetica os 163 termos construidos ao longo das sete
sprints do semestre, a partir da obra Build a Large Language Model (From
Scratch), de Sebastian Raschka. A etiqueta ao lado de cada termo indica onde
ele foi introduzido. Termos que reaparecem em mais de um capitulo trazem
todas as origens.

---

## A

**AdamW**  `[Cap. 5]`

Versão do Adam onde o weight decay é aplicado diretamente nos pesos, separado da atualização do gradiente. Usado no livro com `lr=0.0004` e `weight_decay=0.1`. Guarda duas médias por peso — o estado do otimizador ocupa ~2× o tamanho do modelo.

**Adapter Weights** - Pesos do adaptador  `[Ap. E]`

Só os tensores A e B, salvos à parte. Bastam para recriar o modelo ajustado a partir do checkpoint pré-treinado e ocupam cerca de 1,6% do tamanho do modelo.

**Alpha** - Alfa  `[Ap. E]`

Fator que escala a saída do LoRA. Aqui a escala é `alpha / rank`, como no repositório atual do livro; com alpha = rank, a escala é 1.

**Attention / Self-Attention** - Mecanismo de Atenção / Auto-Atenção  `[Cap. 1]`

Parte do modelo que faz cada token "olhar" para os outros tokens da frase e decidir quais são mais importantes para ele. É o que permite ao modelo entender o contexto, mesmo entre palavras distantes. É o assunto da Sprint 3. Exemplo: em "o animal não atravessou a rua porque ela era larga", a atenção liga "ela" a "rua".

**Attention Mechanism** - Mecanismo de Atenção  `[Cap. 3]`

Permite à rede olhar para qualquer parte da sequência ao gerar cada token, em vez de depender apenas do token anterior. É o que faz os embeddings da Sprint 2 "conversarem" entre si.

**Attention Scores** - Pontuações de Atenção  `[Cap. 3]`

Produto escalar entre dois tokens; valor alto indica que um token é relevante para o outro. São calculados antes do softmax.

**Attention Weights** - Pesos de Atenção  `[Cap. 3]`

Resultado do softmax sobre os Attention Scores. Sempre positivos e com soma 1 por linha — interpretáveis como "quanto cada token contribui".

**Autograd** - Diferenciação automática  `[Ap. A]`

Motor do PyTorch que aplica a regra da cadeia sobre o grafo computacional. Dispensa derivar cada camada à mão.

**Autoregressive Generation** - Geração Autoregressiva  `[Cap. 4]`

Gera um token de cada vez: prevê o próximo, anexa ao texto, repete. Usa só os logits da última posição (a única que viu toda a sequência, por causa da máscara causal).

**Autoregressive Model** - Modelo Autoregressivo  `[Cap. 1]`

Modelo que usa as próprias respostas anteriores para gerar a próxima. É assim que o GPT escreve: gera uma palavra, coloca no texto e usa tudo para gerar a seguinte. Exemplo: gera "Das", depois "ist", depois "ein".

## B

**Backpropagation** - Retropropagação  `[Cap. 5]`

Cálculo dos gradientes de trás para frente usando a regra da cadeia. Uma linha no PyTorch: `loss.backward()`.

**Backpropagation (backward)** - Retropropagação  `[Ap. A]`

Cálculo dos gradientes de trás para frente pelo grafo. `loss.backward()` preenche o `.grad` de cada parâmetro, e chamadas seguidas somam os gradientes.

**Batch / Batch Size** - Lote / Tamanho do Lote  `[Cap. 2]`

Grupo de amostras processadas juntas pelo modelo, e quantas amostras cabem nele. É definido no DataLoader e muda só a primeira dimensão dos tensores, sem mexer no contexto nem no tamanho do embedding. Exemplo: lotes de 8 com contexto 4 têm formato (8, 4).

**BERT (Bidirectional Encoder Representations from Transformers)** - Representações Bidirecionais de Codificadores a partir de Transformers  `[Cap. 1]`

Família de modelos que usa só o Encoder e é treinada para preencher palavras escondidas. Como lê a frase inteira, nos dois sentidos, é boa para classificar textos. É o oposto do GPT. Exemplo: o X (antigo Twitter) usa BERT para detectar conteúdo tóxico.

**Byte Pair Encoding (BPE)** - mantém-se o termo em inglês  `[Cap. 2]`

Tokenizador usado pelo GPT-2 e pelo GPT-3 (biblioteca `tiktoken`) que quebra palavras raras em pedaços conhecidos. Por isso nunca precisa do `<|unk|>`: qualquer palavra, mesmo inventada, pode ser montada com pedaços. Tem um vocabulário bem maior (50.257 tokens) e costuma gerar mais tokens por frase. Exemplo: a mesma frase do livro deu 16 tokens com o tokenizador por palavras e 21 com o BPE.

## C

**Catastrophic Forgetting** - Esquecimento Catastrofico  `[Cap. 6-7]`

Perda do conhecimento adquirido no pre-treino quando todos os pesos sao reajustados sobre um conjunto pequeno. Funcao no modelo: e o risco que justifica o congelamento de camadas no fine-tuning de classificacao. Relacao com outros conceitos: motiva Frozen Layers e, por extensao, LoRA. Exemplo: ajustar os 163 milhoes de parametros do GPT-2 com os 1.045 exemplos de spam sobrescreveria padroes aprendidos em 1,5 bilhao de tokens; congelando os blocos 0 a 10, apenas 4,3% dos parametros mudam.

**Causal Attention** - Atenção Causal  `[Cap. 3]`

Mascara os tokens futuros substituindo seus scores por −∞ antes do softmax (resultado: peso 0). Garante que o modelo só veja o passado ao prever o próximo token — sem isso ele "trapacearia" durante o treinamento.

**Checkpoint** - Ponto de Salvamento  `[Cap. 5]`

Arquivo com pesos do modelo + estado do otimizador. Permite continuar treino ou usar o modelo sem retreinar. Exemplo: `torch.save({"model_state_dict": ..., "optimizer_state_dict": ...}, "checkpoint.pth")`.

**Classification Accuracy** - Acurácia de classificação  `[Cap. 6-7]`

Fração de exemplos classificados corretamente. `acurácia = corretos / total`. É a métrica principal para avaliar o fine-tuning de classificação; complementada por precisão, revocação e F1 quando as classes são desbalanceadas.

**Classification Fine-Tuning** - Ajuste Fino para Classificação  `[Cap. 1 / Cap. 6-7]`

Fine-tuning com textos marcados por categoria. A camada final do modelo é trocada para escolher entre essas categorias. É o assunto do Capítulo 6. Exemplo: "Você ganhou um prêmio, clique aqui" → spam.

**Classification Head** - Cabeça de classificação  `[Cap. 6-7]`

Camada linear adicionada ao topo do GPT para produzir logits de classe. Recebe a representação do último token e projeta para `num_classes` saídas. É a única camada treinada no fine-tuning mais conservador.

**clip_grad_norm_** - Corte pela norma  `[Ap. D]`

Função do PyTorch que, se a norma L2 passar de `max_norm`, multiplica todos os gradientes por `max_norm / norma`. A direção do passo continua a mesma; só o tamanho diminui. Ela devolve a norma original.

**Collate Function** - Função de agrupamento  `[Cap. 6-7]`

Função passada ao `DataLoader` que recebe uma lista de exemplos e os organiza em tensores de lote. No instruction fine-tuning é essencial para alinhar sequências de tamanhos diferentes (padding ou truncagem).

**Computation Graph** - Grafo computacional  `[Ap. A]`

Registro das operações feitas sobre tensores, da entrada até a perda. O PyTorch o monta durante o forward e o percorre de trás para frente para calcular gradientes.

**Context Size / Context Length** - Tamanho de Contexto  `[Cap. 2]`

Quantos tokens o modelo vê de uma vez em cada amostra. É o tamanho da janela deslizante. Quanto maior o contexto, menos amostras o mesmo texto rende. Exemplo: com o "the-verdict.txt" em BPE (5.145 tokens), contexto 2 gerou 2.572 amostras, e contexto 32 gerou só 160.

**Context Vector** - Vetor de Contexto  `[Cap. 3]`

Saída da atenção para um token: soma ponderada dos vetores Value de todos os outros tokens, usando os Attention Weights. Carrega informação de contexto da sequência inteira.

**Cosine Decay** - Decaimento em cosseno  `[Cap. 5 / Ap. D]`

Depois do pico, a taxa desce em meia onda de cosseno até `min_lr`: devagar no começo, mais rápido no meio e devagar de novo no fim. Também chamado de *cosine annealing*.

**Cross Entropy Loss** - Perda de Entropia Cruzada  `[Cap. 5]`

Medida de erro do treino. Olha a probabilidade que o modelo deu ao token certo, tira o log, troca o sinal e faz a média. Quanto menor, melhor. Exemplo do livro: perda inicial ≈ 10,794.

**Cross-Entropy Loss** - Perda de entropia cruzada  `[Ap. A]`

Mede o quanto a probabilidade prevista para a classe certa está longe de 1. É a mesma perda do pré-treino (cap. 5) e do fine-tuning (caps. 6 e 7).

## D

**Data Type (dtype)** - Tipo de dado  `[Ap. A]`

Formato numérico dos elementos de um tensor. Inteiros viram `int64` e números com vírgula viram `float32`, que tem precisão suficiente e é mais rápido na GPU que `float64`.

**DataLoader** - mantém-se o termo em inglês  `[Cap. 2 / Ap. A]`

Componente do PyTorch (`torch.utils.data.DataLoader`) que pega as amostras do Dataset e as entrega em lotes, podendo embaralhar e descartar o último lote incompleto. Liga a preparação dos dados ao treino: os lotes que ele entrega (ainda em Token IDs) passam pela camada de embedding e depois pelo modelo. Exemplo: 5 amostras em lotes de 2 dão 3 lotes, ou 2 se o último incompleto for descartado.

**Dataset** - mantém-se o termo em inglês  `[Cap. 2 / Ap. A]`

Classe do PyTorch (`torch.utils.data.Dataset`) que guarda as amostras e diz como pegar uma delas e quantas existem. No projeto, o `GPTDatasetV1` guarda os pares entrada-alvo criados pela janela deslizante. Exemplo: o "the-verdict.txt" com contexto 8 e passo 8 rende 586 amostras.

**Decoder** - Decodificador  `[Cap. 1]`

Parte do Transformer que gera o texto de saída, um token por vez. É a única parte que o GPT mantém. Exemplo: numa tradução para o alemão, depois de "Das ist ein" o decoder gera "Beispiel".

**Decoder-Only Architecture** - Arquitetura Somente-Decodificador  `[Cap. 1]`

Versão do Transformer que usa só o Decoder. É mais simples e funciona bem para gerar texto. É a arquitetura da família GPT e a que o projeto implementa no Capítulo 4.

**Decoding Strategy** - Estratégia de Decodificação  `[Cap. 5]`

Regra para escolher o próximo token a partir dos logits. Não muda os pesos — só a forma de gerar texto.

**Deep Learning** - Aprendizado Profundo  `[Cap. 1]`

Parte do Machine Learning que usa redes neurais com várias camadas. A rede descobre sozinha os padrões nos dados, sem que alguém precise listar as regras à mão. É a base de todo LLM, na sequência IA → Machine Learning → Deep Learning → LLM. Exemplo: um filtro de spam comum depende de uma lista de palavras suspeitas; uma rede profunda aprende quais são olhando os e-mails.

**Device (CUDA)** - Dispositivo  `[Ap. A]`

Onde os tensores ficam e as contas acontecem: `cpu`, `cuda` (NVIDIA), `mps` (Apple) ou `xpu` (Intel). Modelo e lotes precisam estar no mesmo dispositivo.

**DistributedDataParallel (DDP)** - Paralelismo de dados distribuído  `[Ap. A]`

Treino em várias GPUs, cada uma com uma cópia do modelo e uma fatia dos lotes, com gradientes sincronizados. Exige o backend NCCL, que não existe no Windows.

**Downstream Task** - Tarefa Subsequente  `[Cap. 1]`

A tarefa específica para a qual o modelo é ajustado depois do pré-treinamento. A ordem é sempre: Pretraining → Foundation Model → Fine-Tuning → Downstream Task. Exemplos: classificar spam, responder perguntas médicas, resumir documentos.

**drop_last** - Descartar o último  `[Ap. A]`

Opção do `DataLoader` que descarta o lote final incompleto. Um lote de 1 exemplo gera um gradiente muito ruidoso.

**Dropout**  `[Cap. 3 / Cap. 4]`

Durante o treinamento, zera aleatoriamente uma fração dos Attention Weights. Evita que o modelo dependa demais de relações específicas entre tokens (overfitting). Desligado automaticamente em modo de avaliação.

## E

**Embedding** - Vetor de Representação  `[Cap. 1]`

Lista de números que representa um token. Transforma o texto em algo que a rede consegue calcular, e tokens com sentido parecido ficam com vetores parecidos. É a porta de entrada do Transformer. Exemplo: no GPT-2 pequeno, cada token vira uma lista de 768 números.

**Embedding Layer** - Camada de Embedding  `[Cap. 2]`

Camada do PyTorch (`torch.nn.Embedding`) que funciona como uma tabela: recebe um Token ID e devolve a linha correspondente, um vetor de números. Os valores começam aleatórios e são ajustados no treino. O tamanho da tabela é o tamanho do vocabulário vezes a dimensão do vetor. Exemplo: com o vocabulário do BPE (50.257) e vetores de 256, a tabela tem 12.865.792 parâmetros.

**Emergent Behavior** - Comportamento Emergente  `[Cap. 1]`

Habilidade que o modelo mostra sem ter sido treinado para ela. Aparece por causa do tamanho do modelo e da variedade de textos do treino. Exemplo: o GPT consegue traduzir, mesmo tendo sido treinado só para prever a próxima palavra.

**Encoder** - Codificador  `[Cap. 1]`

Parte do Transformer que lê o texto de entrada e o transforma em vetores com o contexto da frase. O BERT usa só essa parte; o GPT não a usa. Exemplo: numa tradução, o encoder lê a frase em português.

**Epoch** - Época  `[Cap. 5 / Ap. A]`

Uma passada completa por todos os lotes de treino. Com 9 lotes e 10 épocas = 90 passos de atualização.

**Evaluation Dataset** - Dataset de avaliação  `[Cap. 6-7]`

Subconjunto dos dados não usado no treino, reservado para medir o desempenho real do modelo. Separar treino, validação e teste evita que a métrica reflita memorização em vez de generalização.

**Exploding Gradients** - Gradientes explosivos  `[Ap. D]`

Gradientes que ficam muito grandes de repente e fazem a perda saltar. O clipping limita o gradiente, mas com o AdamW o tamanho do passo também depende da média móvel dos gradientes.

## F

**FeedForward Network** - Rede Feed-Forward  `[Cap. 4]`

Duas camadas lineares com GELU no meio. Expande o vetor de 768 → 3.072 e volta para 768. Opera em cada token independentemente e tem 4.722.432 parâmetros no GPT-2 small.

**Few-Shot Learning** - Aprendizado com Poucos Exemplos  `[Cap. 1]`

Fazer uma tarefa a partir de alguns exemplos colocados no próprio pedido, sem treinar o modelo de novo. O Foundation Model já consegue fazer isso. Exemplo: mostrar "gaot => goat" e "sheo => shoe" e depois perguntar "pohne =>".

**Fine-Tuning** - Ajuste Fino  `[Cap. 1 / Cap. 6-7]`

Segunda fase do treino, com poucos dados e rotulados, para especializar o modelo em uma tarefa. Aproveita o que o modelo já aprendeu, por isso é bem mais barato que o pré-treinamento. Tem dois tipos principais: Instruction Fine-Tuning e Classification Fine-Tuning.

**Foundation Model / Base Model** - Modelo de Fundação / Modelo Base  `[Cap. 1]`

O modelo que sai do pré-treinamento. Sabe completar textos, mas ainda não segue instruções direito. Serve de ponto de partida para o fine-tuning. Exemplo: o GPT-3 antes de virar o ChatGPT.

**Frozen Base Model** - Modelo base congelado  `[Ap. E]`

Todos os pesos do GPT-2 com `requires_grad = False`. No LoRA só A e B recebem gradientes; no cap. 6 o último bloco também era treinado.

**Frozen Layers** - Camadas congeladas  `[Cap. 6-7]`

Camadas cujos parâmetros não são atualizados durante o fine-tuning (`param.requires_grad = False`). Preservam o conhecimento pré-treinado e reduzem o custo computacional; apenas as camadas descongeladas aprendem a nova tarefa.

## G

**GELU (Gaussian Error Linear Unit)**  `[Cap. 4]`

Função de ativação do GPT-2. Parecida com ReLU, mas suave para valores negativos (não zera, retorna um valor pequeno negativo). Mantém gradiente nos neurônios negativos, ajudando o treino.

**Generalization** - Generalização  `[Cap. 5]`

Capacidade de acertar em textos nunca vistos. Medida pela diferença entre perda de validação e treino. Quanto menor a diferença, melhor.

**Global Step** - Passo global  `[Ap. D]`

Contador de atualizações dos pesos desde o início do treino, somando todas as épocas. É ele que define em que ponto do cronograma o treino está.

**GPT (Generative Pretrained Transformer)** - Transformer Generativo Pré-Treinado  `[Cap. 1]`

Família de modelos da OpenAI que usa só o Decoder e é feita para gerar texto: completar frases, traduzir, resumir, escrever código. Passa por pré-treinamento e depois por fine-tuning. É o modelo que o projeto constrói. Exemplo: o GPT-3 tem 96 camadas Transformer; o Transformer original tinha 6.

**Gradient** - Gradiente  `[Cap. 5 / Ap. A]`

Derivada parcial da perda em relação a cada parâmetro. Indica para que lado e quanto mudar um peso para a perda diminuir.

**Gradient Clipping** - Corte de Gradiente  `[Cap. 5 / Ap. D]`

Se a norma do gradiente exceder `max_norm`, escala todos os gradientes proporcionalmente. Evita "explosão de gradiente". PyTorch: `clip_grad_norm_(model.parameters(), max_norm=1.0)`.

**Gradient Norm (L2)** - Norma L2 do gradiente  `[Ap. D]`

Raiz da soma dos quadrados de todos os gradientes do modelo, tratados como um vetor só. É a medida que o `clip_grad_norm_` compara com o limite.

**Greedy Decoding** - Decodificação Gulosa  `[Cap. 4]`

Escolhe sempre o token com maior logit (`argmax`). Rápido e determinístico, mas tende a gerar textos repetitivos.

## H

**head_dim** - Dimensão por cabeça  `[Cap. 3]`

`d_out / num_heads`. Cada cabeça opera nesse espaço menor; a concatenação de todas reconstrói a dimensão `d_out` original.

**Hyperparameter** - Hiperparâmetro  `[Cap. 5]`

Configuração escolhida antes do treino que o modelo não aprende: lr, épocas, batch_size, dropout, context_length, etc.

## I

**Inference** - Inferência  `[Cap. 4]`

Usar o modelo para prever sem atualizar pesos. Requer `model.eval()` (desliga dropout) e `torch.no_grad()` (sem gradientes). É o contrário do treinamento (capítulo 5).

**Initial Learning Rate** - Taxa de aprendizado inicial  `[Ap. D]`

Valor do primeiro passo do warmup. O livro usa 0,0001 na demonstração e 0,00001 no treino da seção D.4.

**Input Embedding** - Vetor de Entrada do Modelo  `[Cap. 2]`

A soma do token embedding com o positional embedding: junta "qual é o token" com "onde ele está". É o que entra na primeira camada do Transformer, a atenção da Sprint 3. Tem o mesmo formato do token embedding. Exemplo: (8, 4, 256) para um lote de 8 sequências de 4 tokens.

**Input-Target Pair** - Par Entrada-Alvo  `[Cap. 2]`

Uma sequência de Token IDs (entrada) e a mesma sequência andada uma posição para a frente (alvo). Ensina o modelo a prever o próximo token: para cada posição da entrada, o alvo é o token seguinte. Exemplo: entrada [40, 367, 2885, 1464] e alvo [367, 2885, 1464, 1807].

**Instruction Dataset** - Dataset de instruções  `[Cap. 6-7]`

Conjunto de dados no formato `{instruction, input, output}`. Cada exemplo descreve uma tarefa, fornece contexto opcional e mostra a resposta esperada. Usado no instruction fine-tuning para ensinar o modelo a seguir comandos.

**Instruction Fine-Tuning** - Ajuste Fino por Instruções  `[Cap. 1 / Cap. 6-7]`

Fine-tuning com pares de pedido e resposta. Faz o modelo deixar de só completar texto e passar a obedecer comandos. Foi assim que o ChatGPT surgiu a partir do GPT-3. Exemplo: "Traduza para o alemão: bom dia" → "guten Morgen".

## L

**Language Model Head (LM Head)** - Cabeça do Modelo de Linguagem  `[Cap. 4]`

Camada linear final que transforma o vetor de 768 dimensões em 50.257 logits (um por token do vocabulário). Sem bias. No GPT-2 124M tem 38.597.376 parâmetros (~24% do modelo).

**Large Language Model (LLM)** - Modelo de Linguagem de Grande Escala  `[Cap. 1]`

Rede neural treinada com muito texto para entender e gerar linguagem. "Grande" se refere ao número de parâmetros e à quantidade de texto usada no treino. É o que o projeto constrói, e todos os outros termos deste glossário explicam uma parte dele. Exemplo: o GPT-3 tem 175 bilhões de parâmetros.

**Last Token Representation** - Representacao do Ultimo Token  `[Cap. 6-7]`

Vetor de saida da ultima posicao da sequencia, usado como resumo do texto inteiro na classificacao. Funcao no modelo: e a entrada da classification head. Relacao com outros conceitos: depende da atencao causal do Cap. 3, que faz cada token enxergar apenas os anteriores, de modo que so o ultimo acumulou a sequencia completa. Exemplo: numa mensagem de 128 tokens o modelo produz 128 vetores de 768 dimensoes, e apenas o de indice -1 segue adiante.

**Layer Normalization (LayerNorm)** - Normalização de Camada  `[Cap. 4]`

Ajusta cada vetor de token para média 0 e variância 1, depois aplica scale e shift aprendidos. Aparece duas vezes por bloco e uma vez ao final. Mantém os valores em escala estável durante o treino.

**Learning Rate** - Taxa de Aprendizado  `[Cap. 5 / Ap. A]`

Tamanho do passo de cada atualização. Alta demais → perda oscila ou explode; baixa demais → aprendizado lento. Valor do livro: `4e-4`.

**Learning Rate Schedule** - Cronograma da taxa de aprendizado  `[Ap. D]`

Regra que muda a taxa de aprendizado a cada passo do treino, em vez de mantê-la fixa. O Apêndice D combina warmup e cosine decay.

**Learning Rate Warmup** - Aquecimento da taxa de aprendizado  `[Cap. 5 / Ap. D]`

Começa o treino com uma taxa pequena (`initial_lr`) e sobe em linha reta até o pico (`peak_lr`). Evita passos grandes enquanto os pesos ainda são aleatórios e os gradientes pouco confiáveis.

**LinearWithLoRA** - Linear com LoRA  `[Ap. E]`

Junta uma `nn.Linear` congelada e uma `LoRALayer`: `saída = linear(x) + lora(x)`.

**Log Probability** - Log-probabilidade  `[Cap. 5]`

Logaritmo da probabilidade. Probabilidades pequenas (0,00001) viram números gerenciáveis (−11,5), tornando o cálculo numericamente estável. A cross-entropy é a média dos logs com sinal trocado.

**Logits** - sem tradução  `[Cap. 4 / Ap. A]`

Saída da última camada do modelo — um número por palavra do vocabulário por posição. Quanto maior, mais provável aquela palavra ser a próxima. Ainda não são probabilidades (não somam 1).

**LoRA** - Low-Rank Adaptation  `[Cap. 6-7]`

Técnica de fine-tuning eficiente que congela os pesos originais e adiciona matrizes de baixo rank treináveis em paralelo (`W' = W + A·B`). Reduz drasticamente o número de parâmetros treináveis sem degradar muito o desempenho.

**LoRA (Low-Rank Adaptation)** - Adaptação de posto baixo  `[Ap. E]`

Congela os pesos W de cada camada linear e aprende uma correção ΔW = A · B formada por duas matrizes estreitas. No GPT-2 124M com rank 16, treina 2.666.528 parâmetros.

**LoRALayer** - Camada LoRA  `[Ap. E]`

Módulo que calcula `(alpha / rank) · x · A · B`, o desvio de posto baixo.

**Low-Rank Matrix** - Matriz de posto baixo  `[Ap. E]`

Matriz que pode ser escrita como o produto de duas matrizes estreitas. Uma matriz 768 × 768 de posto 16 cabe em 16 · (768 + 768) = 24.576 números.

## M

**Masked Word Prediction** - Predição de Palavra Mascarada  `[Cap. 1]`

Tarefa usada para treinar o BERT: algumas palavras da frase são escondidas e o modelo precisa adivinhá-las. É o contraponto da Next-Word Prediction do GPT. Exemplo: "Este é um ___ de como eu ___ ser breve".

**Matrix A** - Matriz A  `[Ap. E]`

Primeira matriz do LoRA, de entrada × rank, iniciada como os pesos de uma `nn.Linear` comum (Kaiming uniforme).

**Matrix B** - Matriz B  `[Ap. E]`

Segunda matriz do LoRA, de rank × saída, iniciada com zeros. Por isso, antes do treino, o modelo com LoRA dá exatamente as mesmas saídas que o pré-treinado.

**Matrix Multiplication** - Multiplicação de matrizes  `[Ap. A]`

Operação `A @ B` (ou `A.matmul(B)`). É a conta mais usada num LLM: projeções Q, K, V, pontuações de atenção e camadas lineares.

**max_norm** - Norma máxima  `[Ap. D]`

Limite do gradient clipping. O livro usa 1,0.

**Minimum Learning Rate** - Taxa de aprendizado mínima  `[Ap. D]`

Valor final do cosine decay. Passos finos no fim do treino ajustam os pesos sem desfazer o que já foi aprendido.

**model.train() / model.eval()** - Modo de treino / avaliação  `[Ap. A]`

Liga ou desliga comportamentos que só existem no treino, como dropout. O GPT usa dropout, então a diferença importa a partir do cap. 4.

**Multi-Head Attention** - Atenção Multi-Cabeça  `[Cap. 3]`

Roda várias cabeças de atenção em paralelo, cada uma em um subespaço diferente, e concatena os resultados. Permite capturar ao mesmo tempo relações de tipos distintos (sintaxe, semântica, posição…).

**MultiHeadAttention**  `[Cap. 3]`

Versão eficiente — usa uma única projeção Q/K/V e divide o resultado em cabeças via `view` + `transpose`. É essa que a Sprint 4 reutiliza no `TransformerBlock`.

**MultiHeadAttentionWrapper**  `[Cap. 3]`

Versão didática — cria `num_heads` instâncias de `CausalAttention` e concatena as saídas. Mais fácil de entender, menos eficiente.

**Multilayer Perceptron** - Perceptron multicamadas  `[Ap. A]`

Rede de camadas lineares intercaladas por funções de ativação. A do apêndice tem duas camadas ocultas (30 e 20 neurônios) e 2.213 parâmetros para 50 entradas e 3 saídas.

## N

**Next-Word Prediction** - Predição da Próxima Palavra  `[Cap. 1]`

Tarefa usada para treinar o GPT: dado um trecho de texto, prever a próxima palavra. É dela que vem toda a capacidade de linguagem do modelo. Exemplo: depois de "O céu está", o modelo deve prever algo como "azul".

**nn.Module** - Módulo  `[Ap. A]`

Classe base de toda camada e modelo no PyTorch. Define as camadas no `__init__` e o cálculo no `forward`; o `GPTModel` do cap. 4 também é um `nn.Module`.

**nn.Sequential** - Sequencial  `[Ap. A]`

Contêiner que aplica camadas em ordem. Usado na `NeuralNetwork`, na `FeedForward` e nos `trf_blocks` do GPT.

## O

**Optimizer** - Otimizador  `[Cap. 5]`

Algoritmo que usa os gradientes para atualizar os pesos. SGD usa um passo fixo; Adam/AdamW ajustam o passo por peso com base no histórico dos gradientes.

**Optimizer (SGD)** - Otimizador (gradiente descendente estocástico)  `[Ap. A]`

Atualiza os pesos com `w = w − lr · gradiente`. O livro usa SGD aqui e AdamW no GPT.

**Overfitting** - Sobreajuste  `[Cap. 5]`

O modelo decora o treino em vez de aprender a língua. Visível quando a perda de treino cai mas a de validação para ou sobe. No livro: após 10 épocas, treino 0,391 vs. validação 6,452.

## P

**Padding Token** - Token de preenchimento  `[Cap. 6-7]`

Token especial (`<|endoftext|>` no GPT-2, id 50256) usado para igualar o comprimento das sequências num lote. Os targets das posições de padding recebem `-100` para serem ignorados pela cross-entropy.

**Parameter / Weight** - Parâmetro / Peso  `[Cap. 1]`

Número ajustável dentro da rede, que muda durante o treino. É onde fica guardado o que o modelo aprendeu, e a quantidade de parâmetros indica o tamanho do modelo. Exemplo: o GPT-3 tem 175 bilhões de parâmetros.

**Parameter-Efficient Fine-Tuning (PEFT)** - Fine-tuning eficiente em parâmetros  `[Ap. E]`

Família de técnicas que adaptam um modelo pré-treinado treinando só uma fração pequena dos parâmetros. Gasta menos memória e gera arquivos de ajuste pequenos.

**Peak Learning Rate** - Taxa de aprendizado de pico  `[Ap. D]`

Maior taxa do treino, alcançada no fim do warmup. Em `train_model` ela é o `lr` configurado no otimizador.

**Perplexity** - Perplexidade  `[Cap. 5]`

`exp(cross_entropy)`. Pode ser interpretada como "entre quantas palavras o modelo está em dúvida". Um chute uniforme no vocabulário de 50.257 tokens dá perplexidade ≈ 50.257 e perda ≈ 10,82.

**Positional Embedding** - Vetor de Representação de Posição  `[Cap. 2]`

Vetor que representa a posição do token na frase (0, 1, 2, ...), e não o token em si. É necessário porque a atenção da Sprint 3 não sabe a ordem das palavras. O projeto usa posições absolutas, como o GPT original. Exemplo: o mesmo token nas posições 0 e 1 só fica com vetores diferentes depois de somar o positional embedding.

**Precision / Recall / F1-Score** - Precisao / Revocacao / F1  `[Cap. 6-7]`

Precisao e a fracao de acertos entre os exemplos marcados como positivos; revocacao e a fracao dos positivos reais encontrados; F1 e a media harmonica das duas. Funcao no modelo: medem desempenho em conjuntos desbalanceados, onde a acuracia sozinha engana. Relacao com outros conceitos: derivam da matriz de confusao. Exemplo: no teste do projeto, com VP=144, FP=6 e FN=1, a precisao foi 0,960, a revocacao 0,993 e o F1 0,976.

**Pretrained Weights** - Pesos pré-treinados  `[Cap. 5 / Cap. 6-7]`

Parâmetros de um modelo treinado em grande volume de dados (ex.: GPT-2 treinado em 1,5 B tokens da web). Carregá-los evita treinar do zero e transfere o conhecimento linguístico já adquirido.

**Pretraining** - Pré-Treinamento  `[Cap. 1 / Cap. 5]`

Primeira fase do treino, feita com muito texto bruto e a tarefa de prever a próxima palavra. O modelo aprende a linguagem em geral e vira um Foundation Model. É a fase mais cara. Exemplo: estima-se que o pré-treinamento do GPT-3 custou US$ 4,6 milhões.

**Probabilistic Sampling** - Amostragem Probabilística  `[Cap. 5]`

Sorteia o próximo token proporcionalmente às probabilidades do softmax, em vez de pegar sempre o maior (`argmax`). Gera texto variado.

**PyTorch** - mantém-se o termo em inglês  `[Cap. 1 / Ap. A]`

Biblioteca de Python para Deep Learning, usada pelo livro e pelo projeto. Fornece os tensores, o cálculo automático de gradientes, as camadas prontas e o uso da placa de vídeo. Não é um conceito teórico, é a ferramenta com que todo o modelo é escrito. Exemplo: torch.nn.Linear(768, 768) cria uma camada da rede.

## Q

**Query / Key / Value** - Consulta / Chave / Valor  `[Cap. 3]`

Três projeções aprendidas de cada token. Query pergunta "o que procuro?", Key responde "o que tenho?", Value entrega "o que posso oferecer". Query × Key decide o peso; Value é o que é somado no Context Vector.

## R

**Random Seed** - Semente Aleatória  `[Cap. 5]`

Número que fixa a sequência de valores aleatórios (pesos iniciais, dropout, sorteios). Permite reproduzir experimentos. Livro usa `torch.manual_seed(123)`.

**Rank** - Posto  `[Ap. E]`

Largura interna das matrizes A (entrada × rank) e B (rank × saída). Rank maior dá mais capacidade de ajuste e mais parâmetros; o livro usa 16.

**Raw Text** - Texto Bruto  `[Cap. 1]`

Texto sem rótulos, ou seja, sem ninguém ter marcado respostas nele. Pode ter passado por uma limpeza simples, como tirar formatação. É a matéria-prima do pré-treinamento.

**ReLU** - Unidade linear retificada  `[Ap. A]`

Ativação `max(0, x)`. O GPT usa a GELU, uma versão suave dela (cap. 4).

**replace_linear_with_lora** - Substituir lineares por LoRA  `[Ap. E]`

Percorre o modelo recursivamente e troca cada `nn.Linear` por `LinearWithLoRA`. No projeto aceita uma lista de camadas a ignorar, como o `out_head` que a classificação não usa.

**requires_grad** - Requer gradiente  `[Ap. A]`

Marca um tensor para que o PyTorch guarde o grafo e calcule seu gradiente. Parâmetros de `nn.Module` já vêm com `True`; congelar uma camada é colocar `False` (cap. 6).

**Reshape / View** - Remodelar / Visão  `[Ap. A]`

Mudam o formato de um tensor sem mudar os dados. `view` exige memória contígua e falha numa transposta; `reshape` copia quando precisa.

**Residual Connection / Shortcut Connection** - Conexão Residual / Atalho  `[Cap. 4]`

Soma a entrada com a saída de cada sub-camada: `x + camada(x)`. Cria um caminho curto para o gradiente e preserva a informação original. Só funciona porque entrada e saída têm sempre 768 dimensões.

**Response Evaluation** - Avaliação de respostas  `[Cap. 6-7]`

Medir a qualidade das respostas geradas no instruction fine-tuning. Pode ser feita por comparação com referência (BLEU, ROUGE), por julgamento humano ou por um LLM avaliador (LLM-as-a-judge). Mais subjetiva que a acurácia de classificação.

## S

**Scaled Dot-Product Attention** - Atenção por Produto Escalar Escalonado  `[Cap. 3]`

Os Attention Scores são divididos por √d antes do softmax. Sem isso, em dimensões grandes os scores ficam tão altos que o softmax satura e os gradientes somem.

**Self-Attention** - Autoatenção  `[Cap. 3]`

Variante onde a sequência presta atenção nela mesma — cada token decide o quanto precisa de cada outro token da mesma frase para formar seu vetor de contexto.

**Self-Supervised Learning** - Aprendizado Auto-Supervisionado  `[Cap. 1]`

Forma de treino em que as respostas vêm do próprio texto, sem marcação humana. Como a próxima palavra já está no texto, ela serve de gabarito. É o que permite treinar com volumes enormes de texto. Diferente do Classification Fine-Tuning, que precisa de rótulos feitos por pessoas.

**Sliding Window** - Janela Deslizante  `[Cap. 2]`

Forma de percorrer o texto para criar vários pares entrada-alvo: uma janela de tamanho fixo anda pelo texto, alguns tokens por vez. É o que o `GPTDatasetV1` faz para transformar um texto inteiro em várias amostras de treino. Depende do Context Size (tamanho da janela) e do Stride (tamanho do passo).

**Softmax**  `[Cap. 4 / Ap. A]`

Converte logits em probabilidades (positivos, somam 1). Usado na geração para sortear a próxima palavra e dentro da atenção (capítulo 3).

**Special Context Tokens** - Tokens Especiais de Contexto  `[Cap. 2]`

Tokens extras colocados no vocabulário para situações especiais. O `<|unk|>` substitui palavras desconhecidas e o `<|endoftext|>` marca onde um texto termina e outro começa. Permitem que o tokenizador lide com qualquer texto sem dar erro. Exemplo: com um vocabulário montado a partir de "Firewall bloqueia ataques.", a frase "Firewall investiga ataques." vira "Firewall <|unk|> ataques.".

**state_dict** - Dicionário de Estado  `[Cap. 5 / Ap. A]`

Dicionário PyTorch com nome → pesos de cada camada. Forma padrão de salvar e carregar um modelo. O otimizador também tem o seu.

**Stride** - Passo  `[Cap. 2]`

Quantos tokens a janela deslizante anda de uma amostra para a próxima. Controla a repetição entre amostras: passo igual ao contexto não repete nada, e passo menor gera mais amostras, mas com tokens repetidos. Exemplo: com contexto 32, passo 8 gerou 640 amostras (75% repetidas) e passo 32 gerou 160 (sem repetição).

**Supervised Fine-Tuning** - Ajuste fino supervisionado (SFT)  `[Cap. 6-7]`

Fine-tuning com dados rotulados — cada exemplo tem entrada e saída esperada conhecidas. Classificação com rótulos spam/ham é SFT; instruction fine-tuning com pares instrução/resposta também é SFT.

## T

**Target** - Alvo  `[Cap. 5]`

Token que realmente vem depois de cada posição — a "resposta certa". É a entrada deslocada uma posição para a direita (montado pelo Dataset do capítulo 2).

**Temperature** - Temperatura  `[Cap. 4]`

Divide os logits antes do softmax. Valor < 1 concentra a distribuição (mais previsível); valor > 1 achata (mais variado). Temperatura → 0 equivale à decodificação gulosa.

**Temperature Scaling** - Escalonamento por Temperatura  `[Cap. 5]`

Divide os logits por T antes do softmax. T < 1 → mais previsível; T > 1 → mais variado. T → 0 equivale à decodificação gulosa.

**Tensor** - Tensor  `[Ap. A]`

Arranjo de números com qualquer número de dimensões. Escalar = 0D, vetor = 1D, matriz = 2D; um lote de embeddings do GPT é um tensor 3D `(batch, tokens, emb_dim)`.

**Token** - mantém-se o termo em inglês  `[Cap. 1 / Cap. 2]`

Cada pedaço de texto produzido pela tokenização: uma palavra, parte de uma palavra ou um sinal de pontuação. Todo o resto do pipeline trabalha com eles: cada token vira um Token ID e depois um embedding. Exemplo: o texto do capítulo, "the-verdict.txt" (20.479 caracteres), vira 4.690 tokens com o tokenizador por palavras.

**Token Embedding** - Vetor de Representação do Token  `[Cap. 2]`

O vetor que a camada de embedding devolve para cada Token ID. Troca um número sem significado por uma lista de números que o modelo pode ajustar para representar o sentido do token. É a ideia de Embedding do Capítulo 1 aplicada na prática. Exemplo: um lote de 8 sequências de 4 tokens, formato (8, 4), vira (8, 4, 256) com vetores de 256.

**Token ID** - mantém-se o termo em inglês  `[Cap. 2]`

Número que identifica um token no vocabulário. É a forma como o texto entra no computador: o modelo nunca vê a palavra "gato", só o número dela. O ID é só um índice e não diz nada sobre o significado. Exemplo: no BPE do GPT-2, "Hello" é o ID 15496.

**Tokenization / Tokenizer** - Tokenização / Tokenizador  `[Cap. 2]`

Processo de cortar o texto em pedaços menores, os tokens, e o componente que faz isso. É o primeiro passo entre o texto e o modelo, e o resultado é usado para montar o vocabulário. Pode ser simples, separando por espaços e pontuação, ou mais elaborado, como o BPE do GPT. Exemplo: "Hello, world." vira ["Hello", ",", "world", "."].

**Tokens Seen** - Tokens Vistos  `[Cap. 5]`

Total de tokens que passaram pelo modelo no treino. Permite comparar treinos com tamanhos de lote diferentes. Cresce `batch_size × context_length` por passo.

**Top-k Sampling** - Amostragem Top-k  `[Cap. 4 / Cap. 5]`

Mantém só os k tokens com maiores logits; descarta o resto (logit = −∞). Evita escolhas absurdas mesmo com temperatura alta. Livro usa `top_k=25, T=1.4`.

**torch.no_grad()** - Sem gradiente  `[Ap. A]`

Bloco em que o PyTorch não monta o grafo. Usado na avaliação e na geração de texto: mais rápido e com menos memória.

**Train Mode / Eval Mode** - Modo de Treino / Avaliação  `[Cap. 5]`

`model.train()` liga dropout; `model.eval()` desliga. Em avaliação usa-se também `torch.no_grad()` para não calcular gradientes e economizar memória.

**train_model** - Laço de treino modificado  `[Ap. D]`

Função de `src/training/treino.py` que soma ao `train_model_simple` do cap. 5 o cronograma de warmup e cosine e o gradient clipping, e registra a taxa usada em cada passo.

**Trainable Parameter Fraction** - Fração de parâmetros treináveis  `[Ap. E]`

Parâmetros treinados divididos pelos parâmetros do modelo original. Neste projeto: 4,35% no cap. 6 e 1,64% com LoRA rank 16.

**Trainable Parameters** - Parâmetros treináveis  `[Cap. 6-7]`

Parâmetros com `requires_grad = True`, que recebem gradientes e são atualizados pelo otimizador. No fine-tuning de classificação do livro: apenas a `classification_head` e os últimos blocos Transformer são treináveis.

**Training Batch** - Lote de treinamento  `[Cap. 6-7]`

Subconjunto de exemplos processados juntos em um passo do otimizador. No fine-tuning de classificação, cada lote contém pares `(texto, rótulo)`; no instruction fine-tuning, pares `(prompt formatado, resposta alvo)`.

**Training Loop** - Laço de Treinamento  `[Cap. 5 / Ap. A]`

Repetição que ajusta os pesos: zera gradientes → forward → perda → backward → optimizer.step(). Repete para cada lote de cada época.

**Training Set / Validation Set** - Conjunto de Treino / Validação  `[Cap. 5]`

O texto é dividido antes de tokenizar. O modelo aprende só com o treino; a validação mede se ele generaliza. No livro: 90% treino, 10% validação de *The Verdict*.

**Training Stability** - Estabilidade do treino  `[Ap. D]`

Quanto a perda cai de forma suave, sem saltos nem divergência. Warmup, cosine decay e clipping existem para melhorá-la, sobretudo com taxas de aprendizado altas.

**Training Step / Iteration** - Passo de Treino  `[Cap. 5]`

Uma atualização dos pesos a partir de um lote. O livro conta os passos em `global_step` e avalia a cada `eval_freq` passos.

**Transfer Learning** - Aprendizado por transferência  `[Cap. 6-7]`

Estratégia de usar um modelo treinado em uma tarefa como ponto de partida para outra. No contexto de LLMs: pré-treinar em texto geral → fine-tuning em tarefa específica (classificação, instrução etc.).

**Transformer** - mantém-se o termo em inglês  `[Cap. 1 / Cap. 4]`

Arquitetura de rede neural criada em 2017 no artigo "Attention Is All You Need", inicialmente para tradução. Tem duas partes, o Encoder e o Decoder, ligadas pela Attention. Quase todos os LLMs atuais usam essa arquitetura. Observação do livro: nem todo Transformer é um LLM, e nem todo LLM é um Transformer.

**Transformer Block** - Bloco Transformer  `[Cap. 4]`

Unidade que se repete N vezes no GPT. Cada bloco aplica LayerNorm → Multi-Head Attention → atalho, depois LayerNorm → FeedForward → atalho. No GPT-2 small, 12 blocos empilhados; cada um tem 7.085.568 parâmetros.

## V

**Vanishing Gradient** - Desaparecimento do Gradiente  `[Cap. 4]`

Em redes profundas, o gradiente encolhe a cada camada ao voltar. As conexões residuais e a LayerNorm são as principais defesas contra esse problema no GPT.

**Vocabulary** - Vocabulário  `[Cap. 2]`

Lista de todos os tokens diferentes que o modelo conhece, cada um com seu número. Funciona como um dicionário nos dois sentidos: token → número e número → token. Uma palavra que não está nele precisa virar um token especial ou ser quebrada em partes pelo BPE. Exemplo: o vocabulário do "the-verdict.txt" tem 1.132 entradas (1.130 tokens mais 2 especiais).

## W

**Warmup Steps** - Passos de aquecimento  `[Ap. D]`

Quantos passos o warmup dura. O livro usa 20% do total: com 9 lotes por época e 15 épocas, `int(0,2 × 135) = 27`.

**Weight Decay** - Decaimento de Pesos  `[Cap. 5]`

Puxa os pesos em direção a zero a cada passo. Regularização que ajuda a evitar overfitting. Parte do AdamW.

**Weight Merging** - Mesclagem de pesos  `[Ap. E]`

Soma `(alpha / rank) · (A · B)ᵀ` em W uma vez depois do treino. O modelo volta a ter só camadas `nn.Linear` e a inferência fica sem custo extra, com as mesmas saídas.

**Weight Tying** - Compartilhamento de Pesos  `[Cap. 4]`

Usar a mesma matriz para o embedding de tokens e para o LM Head. Reduz parâmetros de 163M para 124M. O livro não usa no capítulo 4, mas carrega com weight tying no capítulo 5.

**Weight Update (ΔW)** - Atualização dos pesos  `[Ap. E]`

O que o fine-tuning soma aos pesos pré-treinados. No fine-tuning comum ΔW tem o tamanho de W; no LoRA ela é aproximada por A · B.

## Z

**Zero-Shot Learning** - Aprendizado sem Exemplos  `[Cap. 1]`

Fazer uma tarefa nova só com a instrução, sem nenhum exemplo. É um tipo de comportamento emergente. Exemplo: pedir "Traduza para o alemão: breakfast =>" sem mostrar nada antes.

**zero_grad / step**  `[Cap. 5]`

`optimizer.zero_grad()` apaga gradientes do passo anterior (o PyTorch os acumula). `optimizer.step()` aplica a atualização. Ordem obrigatória: zero_grad → forward → loss → backward → step.

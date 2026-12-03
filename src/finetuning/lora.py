# Apendice E - Build a Large Language Model (from scratch) - Sebastian Raschka
# Asphal LLM

# LoRA (Low-Rank Adaptation): em vez de ajustar a matriz de pesos W de cada
# camada linear, congela-se W e aprende-se um acrescimo de posto baixo.
#
#     W' = W + (alpha / rank) * (A @ B)
#
# com A de forma (entrada, rank) e B de forma (rank, saida). Como rank e
# pequeno, A e B juntos tem muito menos parametros que W.
#
# B comeca zerada, entao no inicio o acrescimo e exatamente zero e o modelo
# se comporta como antes. O ajuste parte do que ja foi aprendido.

import math

import torch
from torch import nn


class LoRALayer(nn.Module):
    # O acrescimo de posto baixo, sozinho.

    def __init__(self, in_dim, out_dim, rank, alpha):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank

        self.A = nn.Parameter(torch.empty(in_dim, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

        # B zerada: no primeiro passo o LoRA nao altera nada.
        self.B = nn.Parameter(torch.zeros(rank, out_dim))

    def forward(self, x):
        return self.scale * (x @ self.A @ self.B)


class LinearWithLoRA(nn.Module):
    # Embrulha uma nn.Linear existente e soma o acrescimo do LoRA.

    def __init__(self, linear, rank, alpha):
        super().__init__()
        self.linear = linear
        self.lora = LoRALayer(linear.in_features, linear.out_features, rank, alpha)

    def forward(self, x):
        return self.linear(x) + self.lora(x)

    def mesclar(self):
        # Devolve uma nn.Linear comum com o LoRA ja incorporado aos pesos.

        # A nn.Linear calcula x @ W.T, o LoRA calcula x @ (A @ B).
        # Para somar os dois num unico W e preciso transpor o acrescimo.
        with torch.no_grad():
            delta = self.lora.scale * (self.lora.A @ self.lora.B)
            novo = nn.Linear(
                self.linear.in_features,
                self.linear.out_features,
                bias=self.linear.bias is not None,
            )
            novo.weight.copy_(self.linear.weight + delta.T)
            if self.linear.bias is not None:
                novo.bias.copy_(self.linear.bias)
        return novo


def replace_linear_with_lora(model, rank, alpha, ignorar=None):
    # Troca, recursivamente, toda nn.Linear por LinearWithLoRA.

    # `ignorar` recebe nomes de atributos que devem ficar como estao.
    ignorar = set(ignorar or ())
    for nome, filho in list(model.named_children()):
        if nome in ignorar:
            continue
        if isinstance(filho, nn.Linear):
            setattr(model, nome, LinearWithLoRA(filho, rank, alpha))
        else:
            replace_linear_with_lora(filho, rank, alpha, ignorar)
    return model


def mesclar_lora(model):
    # Substitui todo LinearWithLoRA por uma nn.Linear equivalente.

    # Depois disso a inferencia volta a custar o mesmo que o modelo original.
    for nome, filho in list(model.named_children()):
        if isinstance(filho, LinearWithLoRA):
            setattr(model, nome, filho.mesclar())
        else:
            mesclar_lora(filho)
    return model


def preparar_classificador_lora(model, rank, alpha):
    # Congela o modelo inteiro e aplica LoRA, menos na out_head.

    # A out_head projeta para os 50.257 tokens do vocabulario e nao participa
    # da classificacao, entao adaptar aquela matriz seria desperdicio.
    for p in model.parameters():
        p.requires_grad = False

    replace_linear_with_lora(model, rank=rank, alpha=alpha, ignorar={"out_head"})
    return model


def contar_parametros(model):
    # Devolve (treinaveis, total).
    treinaveis = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return treinaveis, total


def parametros_lora_esperados(cfg, rank, num_classes=2):
    # Conta analitica dos parametros de LoRA num GPTClassifier.

    # Por bloco Transformer sao seis camadas lineares adaptadas:
    #   W_query, W_key, W_value, out_proj   (emb -> emb)
    #   ff.layers.0                         (emb -> 4*emb)
    #   ff.layers.2                         (4*emb -> emb)
    # Cada uma contribui com rank * (entradas + saidas).
    d = cfg["emb_dim"]

    por_bloco = (
        4 * rank * (d + d)
        + rank * (d + 4 * d)
        + rank * (4 * d + d)
    )
    cabeca = rank * (d + num_classes)

    return cfg["n_layers"] * por_bloco + cabeca


def state_dict_lora(model):
    # So os tensores A e B, que e o que precisa ser salvo apos o ajuste.

    # Num GPT-2 124M com rank 16 isso da cerca de 1,6% do tamanho do modelo.
    return {
        k: v.detach().clone()
        for k, v in model.state_dict().items()
        if k.endswith(".lora.A") or k.endswith(".lora.B")
    }

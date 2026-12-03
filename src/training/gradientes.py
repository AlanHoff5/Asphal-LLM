# Apendice D - Build a Large Language Model (from scratch) - Sebastian Raschka
# Asphal LLM

# Inspecao de gradientes, usada para entender o gradient clipping.

import torch


def find_highest_gradient(model):
    # Maior valor entre todos os gradientes. None antes do primeiro backward().
    maior = None
    for p in model.parameters():
        if p.grad is None:
            continue
        maximo = p.grad.data.max()
        if maior is None or maximo > maior:
            maior = maximo
    return maior


def norma_do_gradiente(model, norm_type=2.0):
    # Norma L2 de TODOS os gradientes concatenados.

    # E o mesmo valor que clip_grad_norm_ devolve. Se a norma passa de
    # max_norm, todos os gradientes sao multiplicados pelo mesmo fator:
    # o passo encolhe, a direcao permanece.
    normas = [
        torch.linalg.vector_norm(p.grad.detach(), ord=norm_type)
        for p in model.parameters()
        if p.grad is not None
    ]
    if not normas:
        return 0.0
    return torch.linalg.vector_norm(torch.stack(normas), ord=norm_type).item()

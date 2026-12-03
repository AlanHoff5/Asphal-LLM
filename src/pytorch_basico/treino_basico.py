# Apendice A - Build a Large Language Model (from scratch) - Sebastian Raschka
# Asphal LLM

import torch
import torch.nn.functional as F


def _dispositivo_do_modelo(model):
    # Modelos sem parametros ficam na CPU.
    for p in model.parameters():
        return p.device
    return torch.device("cpu")


def treinar_rede(model, train_loader, optimizer, num_epochs=3,
                 device=None, verbose=True):
    # Treina com cross-entropy e devolve a perda de cada lote.

    # Zerar os gradientes antes do backward e obrigatorio: o PyTorch acumula.
    if device is None:
        device = torch.device("cpu")
    model.to(device)

    perdas = []
    for epoch in range(num_epochs):
        model.train()
        for batch_idx, (features, labels) in enumerate(train_loader):
            features, labels = features.to(device), labels.to(device)

            logits = model(features)
            loss = F.cross_entropy(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            perdas.append(loss.item())
            if verbose:
                print(f"Epoca {epoch+1:03d}/{num_epochs:03d}"
                      f" | Lote {batch_idx:03d}"
                      f" | Perda {loss.item():.2f}")

    model.eval()
    return perdas


def compute_accuracy(model, dataloader, device=None):
    if device is None:
        device = _dispositivo_do_modelo(model)

    model.eval()
    corretos, total = 0, 0

    for features, labels in dataloader:
        features, labels = features.to(device), labels.to(device)
        with torch.no_grad():
            logits = model(features)
        previsoes = torch.argmax(logits, dim=-1)
        corretos += (previsoes == labels).sum().item()
        total += labels.numel()

    return corretos / total if total else 0.0

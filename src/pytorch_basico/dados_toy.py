# Apendice A - Build a Large Language Model (from scratch) - Sebastian Raschka
# Asphal LLM

# Conjunto de brinquedo usado no Apendice A para demonstrar Dataset e DataLoader.

import torch
from torch.utils.data import DataLoader, Dataset


def dados_toy():
    # Devolve (X_train, y_train, X_test, y_test) com os valores do livro.
    X_train = torch.tensor([
        [-1.2,  3.1],
        [-0.9,  2.9],
        [-0.5,  2.6],
        [ 2.3, -1.1],
        [ 2.7, -1.5],
    ])
    y_train = torch.tensor([0, 0, 0, 1, 1])

    X_test = torch.tensor([
        [-0.8,  2.8],
        [ 2.6, -1.6],
    ])
    y_test = torch.tensor([0, 1])

    return X_train, y_train, X_test, y_test


class ToyDataset(Dataset):
    # Dataset minimo: guarda features e rotulos e devolve um par por indice.

    def __init__(self, X, y):
        self.features = X
        self.labels = y

    def __getitem__(self, index):
        return self.features[index], self.labels[index]

    def __len__(self):
        return self.labels.shape[0]


def criar_loaders_toy(batch_size=2, drop_last=True, shuffle=True, num_workers=0):
    # Cria os DataLoaders de treino e teste.

    # drop_last=True no treino descarta o ultimo lote incompleto, como no livro:
    # com 5 exemplos e batch_size=2 sobram 2 lotes em vez de 3.
    X_train, y_train, X_test, y_test = dados_toy()

    train_loader = DataLoader(
        dataset=ToyDataset(X_train, y_train),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
    )
    test_loader = DataLoader(
        dataset=ToyDataset(X_test, y_test),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )
    return train_loader, test_loader

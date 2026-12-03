# Apendice A - Build a Large Language Model (from scratch) - Sebastian Raschka
# Asphal LLM

# Perceptron multicamadas: duas camadas ocultas (30 e 20) com ReLU.

import torch


class NeuralNetwork(torch.nn.Module):

    def __init__(self, num_inputs, num_outputs):
        super().__init__()

        self.layers = torch.nn.Sequential(
            torch.nn.Linear(num_inputs, 30),
            torch.nn.ReLU(),

            torch.nn.Linear(30, 20),
            torch.nn.ReLU(),

            torch.nn.Linear(20, num_outputs),
        )

    def forward(self, x):
        # Devolve logits brutos. O softmax fica por conta da funcao de perda.
        return self.layers(x)


def contar_parametros_treinaveis(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def parametros_esperados(num_inputs, num_outputs):
    # Conta analitica: cada linear tem (entradas x saidas) pesos + (saidas) vieses.
    return (
        num_inputs * 30 + 30
        + 30 * 20 + 20
        + 20 * num_outputs + num_outputs
    )

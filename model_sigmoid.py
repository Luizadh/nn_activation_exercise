import matplotlib.pyplot as plt
import numpy as np

# Dataset: prever se uma pessoa passou na prova baseado em estudo e sono
# Entradas (X):
#   Coluna 0 → horas de estudo por semana
#   Coluna 1 → horas de sono por noite
# Saída (y):
#   0 → não passou na prova
#   1 → passou na prova

X = np.array([
    [1, 5],
    [2, 7],
    [5, 6],
    [6, 8],
    [3, 4],
    [4, 7],
])

y = np.array([
    [0],
    [0],
    [1],
    [1],
    [0],
    [1],
])


# Funções de ativação
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return sigmoid(x) * (1 - sigmoid(x))

# Hiperparâmetros
learning_rate = 0.1
epochs = 10000

# Inicialização dos pesos e viés
np.random.seed(42)
weights_1 = np.random.randn(2, 1)  # Camada 1: 2 entradas -> 1 neurônio
bias_1 = np.random.randn()
weights_2 = np.random.randn(1, 1)  # Camada 2: 1 entrada -> 1 neurônio
bias_2 = np.random.randn()

# Escolha da função de ativação
activation_function = sigmoid
activation_derivative = sigmoid_derivative

# Treinamento da rede
errors = []
for epoch in range(epochs):
    # Forward pass
    weighted_sum_1 = np.dot(X, weights_1) + bias_1
    output_1 = activation_function(weighted_sum_1)
    weighted_sum_2 = np.dot(output_1, weights_2) + bias_2
    output_2 = activation_function(weighted_sum_2)

    # Cálculo do erro
    error = y - output_2
    errors.append(np.mean(np.square(error)))

    # Backpropagation
    d_error = -2 * error / len(X)
    d_output_2 = activation_derivative(weighted_sum_2)
    gradient_2 = d_error * d_output_2
    d_output_1 = activation_derivative(weighted_sum_1)
    gradient_1 = np.dot(gradient_2, weights_2.T) * d_output_1

  
    weights_2 -= learning_rate * np.dot(output_1.T, gradient_2)
    bias_2 -= learning_rate * np.sum(gradient_2)
    weights_1 -= learning_rate * np.dot(X.T, gradient_1)
    bias_1 -= learning_rate * np.sum(gradient_1)

    if epoch % 1000 == 0:
        print(f"Época {epoch}, Erro: {errors[-1]}")


print("Saída final com Sigmoid:")
print(output_2)


# Plot do erro ao longo do treinamento
plt.plot(range(epochs), errors)
plt.title("Erro ao longo do treinamento - Sigmoid")
plt.xlabel("Época")
plt.ylabel("Erro")
plt.show()

# Teste da rede treinada
print("\nTeste da rede treinada - Sigmoid:")
for i in range(len(X)):
    # Forward pass
    weighted_sum_1 = np.dot(X[i], weights_1) + bias_1
    output_1 = activation_function(weighted_sum_1)

    weighted_sum_2 = np.dot(output_1, weights_2) + bias_2
    output_2 = activation_function(weighted_sum_2)

    print(f"Entrada: {X[i]}, Saída esperada: {y[i]}, Saída da rede: {output_2}")
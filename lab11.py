import numpy as np
np.random.seed(42)
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_deriv(s):
    return s * (1 - s)

def softmax(x):
    exp = np.exp(x)
    return exp / np.sum(exp, axis=1, keepdims=True)


# ---------- Данные: числа 0-15 в двоичном виде (4 бита) ----------
x = np.array([[int(b) for b in format(n, "04b")] for n in range(16)])
y = np.eye(16)  # 16 выходов: по одному нейрону на каждое число 0..15

# ---------- Параметры сети ----------
input_size = len(x[0])    # 4
hidden_size = 30
output_size = len(y[0])
learning_rate = 0.5
epochs = 10000

weight_hid = 2 * np.random.random((input_size, hidden_size)) - 1
weight_out = 2 * np.random.random((hidden_size, output_size)) - 1

# ---------- Обучение ----------
for epoch in range(epochs):
    layer_hid = sigmoid(x.dot(weight_hid))
    layer_out = softmax(layer_hid.dot(weight_out))

    layer_out_delta = (layer_out - y) / len(layer_out)
    layer_hid_delta = layer_out_delta.dot(weight_out.T) * sigmoid_deriv(layer_hid)

    weight_out -= learning_rate * layer_hid.T.dot(layer_out_delta)
    weight_hid -= learning_rate * x.T.dot(layer_hid_delta)

    if epoch % 2000 == 0:
        print(f"Эпоха {epoch}, ошибка: {np.sum((layer_out - y) ** 2):.4f}")


# ---------- Проверка ----------
def predict(inp):
    layer_hid = sigmoid(inp.dot(weight_hid))
    layer_out = softmax(layer_hid.dot(weight_out))
    return np.argmax(layer_out), np.max(layer_out)


correct = 0
for n in range(len(x)):
    inp = x[n]                                # строка с номером n
    pred, prob = predict(np.array([inp]))
    if pred == n:                             # угадала сеть или нет
        correct += 1
    print(f"{inp} -> предсказано {pred} (ожидалось {n}), вероятность {prob:.3f}")

print(f"\nВерно определено: {correct} из {len(x)}")


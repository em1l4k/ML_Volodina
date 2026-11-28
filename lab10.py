import numpy as np
from tensorflow.keras.datasets import mnist


# 1. Функции активации

def sigmoid(x):
    x = np.clip(x, -500, 500)
    return 1 / (1 + np.exp(-x))


def tanh(x):
    return np.tanh(x)


def relu(x):
    return np.maximum(0, x)


# 2. Производные функций активации

def activation_derivative(x, activated):
    if activation_name == "sigmoid":
        return activated * (1 - activated)

    elif activation_name == "tanh":
        return 1 - activated ** 2

    elif activation_name == "relu":
        return (x > 0).astype(float)


# 3. Выбираем функцию активации

activation_name = "sigmoid"

# Количество нейронов скрытого слоя
hidden_size = 50


# 4. Загружаем MNIST
(x_train, y_train), (x_test, y_test) = mnist.load_data()

train_images = x_train[:1000].reshape(1000, 784) / 255.0
train_labels = y_train[:1000]

test_images = x_test[:10000].reshape(10000, 784) / 255.0
test_labels = y_test[:10000]


# 5. One-Hot Encoding

one_hot_labels = np.zeros((len(train_labels), 10))

for i in range(len(train_labels)):
    one_hot_labels[i][train_labels[i]] = 1

train_labels = one_hot_labels


one_hot_labels = np.zeros((len(test_labels), 10))

for i in range(len(test_labels)):
    one_hot_labels[i][test_labels[i]] = 1

test_labels = one_hot_labels


# 6. Создаём веса

np.random.seed(42)

weight_hid = (
    0.2 * np.random.random((784, hidden_size)) - 0.1
)

weight_out = (
    0.2 * np.random.random((hidden_size, 10)) - 0.1
)


# 7. Параметры обучения

learning_rate = 0.01
num_epoch = 100
batch_size = 50


# 8. Обучение нейросети

for epoch in range(num_epoch):

    for j in range(len(train_images) // batch_size):

        batch_start = batch_size * j
        batch_end = batch_size * (j + 1)

        # Входной слой
        layer_in = train_images[batch_start:batch_end]

        # Скрытый слой до активации
        layer_hid_input = np.dot(layer_in, weight_hid)

        # Применяем выбранную функцию активации
        if activation_name == "sigmoid":
            layer_hid_activation = sigmoid(layer_hid_input)

        elif activation_name == "tanh":
            layer_hid_activation = tanh(layer_hid_input)

        elif activation_name == "relu":
            layer_hid_activation = relu(layer_hid_input)

        # Dropout
        dropout_mask = np.random.randint(
            2, size=layer_hid_activation.shape
        )

        layer_hid = layer_hid_activation * dropout_mask * 2

        # Выходной слой
        layer_out = np.dot(layer_hid, weight_out)

        # Вычисляем ошибку
        layer_out_delta = (
            layer_out - train_labels[batch_start:batch_end]
        ) / batch_size

        # Обратное распространение ошибки
        layer_hid_delta = (
            layer_out_delta.dot(weight_out.T)
            * activation_derivative(
                layer_hid_input,
                layer_hid_activation
            )
            * dropout_mask * 2
        )

        # Обновляем веса выходного слоя
        weight_out -= (
            learning_rate
            * layer_hid.T.dot(layer_out_delta)
        )

        # Обновляем веса скрытого слоя
        weight_hid -= (
            learning_rate
            * layer_in.T.dot(layer_hid_delta)
        )



# 9. Проверка точности без Dropout

def calculate_accuracy(images, labels):

    correct_answers = 0

    for j in range(len(images)):

        layer_in = images[j:j + 1]

        layer_hid_input = np.dot(layer_in, weight_hid)

        if activation_name == "sigmoid":
            layer_hid = sigmoid(layer_hid_input)

        elif activation_name == "tanh":
            layer_hid = tanh(layer_hid_input)

        elif activation_name == "relu":
            layer_hid = relu(layer_hid_input)

        layer_out = np.dot(layer_hid, weight_out)

        correct_answers += int(
            np.argmax(layer_out) == labels[j]
        )

    return correct_answers * 100 / len(images)


# 10. Выводим результаты

train_accuracy = calculate_accuracy(
    train_images, y_train[:1000]
)

test_accuracy = calculate_accuracy(
    test_images, y_test[:10000]
)

print("--------------------------------")
print("Activation:", activation_name)
print("Hidden neurons:", hidden_size)
print("Train Accuracy:", round(train_accuracy, 2), "%")
print("Test Accuracy:", round(test_accuracy, 2), "%")

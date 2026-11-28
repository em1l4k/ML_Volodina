
import numpy as np
from tensorflow.keras.datasets import mnist


# 1. Функция активации ReLU
def relu(x):
    return x * (x > 0)


# Производная ReLU
def reluderiv(x):
    return (x > 0)


# 2. Количество данных
train_images_count = 10000
test_images_count = 10000

pixels_per_image = 28 * 28
digits_num = 10


# 3. Загружаем MNIST
(x_train, y_train), (x_test, y_test) = mnist.load_data()


# 4. Подготавливаем обучающие изображения
train_images = x_train[:train_images_count].reshape(
    train_images_count, pixels_per_image
) / 255.0

train_labels = y_train[:train_images_count]


# 5. Подготавливаем тестовые изображения
test_images = x_test[:test_images_count].reshape(
    test_images_count, pixels_per_image
) / 255.0

test_labels = y_test[:test_images_count]


# 6. Преобразуем ответы в One-Hot Encoding
one_hot_labels = np.zeros((len(train_labels), digits_num))

for i in range(len(train_labels)):
    one_hot_labels[i][train_labels[i]] = 1

train_labels = one_hot_labels


one_hot_labels = np.zeros((len(test_labels), digits_num))

for i in range(len(test_labels)):
    one_hot_labels[i][test_labels[i]] = 1

test_labels = one_hot_labels


# 7. Создаём веса нейросети
np.random.seed(2)

hidden_size = 75

weight_hid = (
    0.2 * np.random.random((pixels_per_image, hidden_size)) - 0.1
)

weight_out = (
    0.2 * np.random.random((hidden_size, digits_num)) - 0.1
)


# 8. Параметры обучения
learning_rate = 0.05
num_epoch = 200

# Размер пакета
batch_size = 25


# 9. Обучение нейросети
for epoch in range(num_epoch):

    correct_answers = 0

    for j in range(int(len(train_images) / batch_size)):

        # Определяем границы пакета
        batch_start = batch_size * j
        batch_end = batch_size * (j + 1)

        # Входной слой
        layer_in = train_images[batch_start:batch_end]

        # Скрытый слой
        layer_hid = relu(np.dot(layer_in, weight_hid))

        # DROP OUT
        # Создаём случайную маску из 0 и 1
        dropout_mask = np.random.randint(
            2, size=layer_hid.shape
        )

        # Отключаем часть нейронов и умножаем оставшиеся на 2
        layer_hid *= dropout_mask * 2

        # Выходной слой
        layer_out = np.dot(layer_hid, weight_out)

        # Считаем количество правильных ответов
        for k in range(batch_size):
            correct_answers += int(
                np.argmax(layer_out[k:k + 1]) ==
                np.argmax(
                    train_labels[batch_start + k:batch_start + k + 1]
                )
            )

        # Вычисляем среднюю ошибку пакета
        layer_out_delta = (
            layer_out - train_labels[batch_start:batch_end]
        ) / batch_size

        # Передаём ошибку на скрытый слой с учётом Dropout
        layer_hid_delta = (
            layer_out_delta.dot(weight_out.T)
            * reluderiv(layer_hid)
            * dropout_mask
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

    # Выводим точность обучения
    accuracy = correct_answers * 100 / len(train_images)

    print("Epoch: ", epoch + 1)
    print("Accuracy: ", round(accuracy, 2), "%")


# 10. Проверяем нейросеть на тестовых данных
correct_answers = 0

for j in range(len(test_images)):

    layer_in = test_images[j:j + 1]

    # Скрытый слой БЕЗ Dropout
    layer_hid = relu(np.dot(layer_in, weight_hid))

    # Выходной слой
    layer_out = np.dot(layer_hid, weight_out)

    correct_answers += int(
        np.argmax(layer_out) ==
        np.argmax(test_labels[j:j + 1])
    )


# Итоговая точность
test_accuracy = correct_answers * 100 / len(test_images)

print("--------------------------------")
print("Test Accuracy: ", round(test_accuracy, 2), "%")

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from tensorflow import keras


MODEL_PATH = Path(__file__).resolve().with_name("lab6_mnist.keras")


def load_image(path, invert=False):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB").convert("L")
        if invert:
            image = ImageOps.invert(image)
        image = ImageOps.pad(image, (28, 28), Image.Resampling.LANCZOS, color=0)
        return np.asarray(image, dtype=np.uint8)[None, ..., None]


def evaluate_test(model):
    _, (images, labels) = keras.datasets.mnist.load_data()
    scores = model.evaluate(images[..., None], labels, batch_size=128, verbose=0, return_dict=True)
    print(f"MNIST test ({len(labels)} изображений):")
    print(f"Loss: {scores['loss']:.6f}")
    print(f"Accuracy: {scores['accuracy']:.2%}")
    correct = round(scores["accuracy"] * len(labels))
    print(f"Верно: {correct}/{len(labels)}; ошибок: {len(labels) - correct}")


def main():
    parser = ArgumentParser(description="Проверка сохранённого классификатора цифр.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--test", action="store_true", help="Оценить точность на тесте MNIST.")
    source.add_argument("--image", type=Path, help="Путь к PNG или JPEG с одной цифрой.")
    parser.add_argument("--invert", action="store_true", help="Тёмная цифра на светлом фоне.")
    parser.add_argument("--label", type=int, choices=range(10), help="Известная метка изображения.")
    args = parser.parse_args()
    if args.test and (args.invert or args.label is not None):
        parser.error("--invert и --label применяются только к --image")
    if not MODEL_PATH.is_file():
        parser.error(f"Модель {MODEL_PATH.name} не найдена. Сначала запустите lab6.py.")

    if args.test:
        evaluate_test(keras.models.load_model(MODEL_PATH))
        return

    try:
        image = load_image(args.image, args.invert)
    except (OSError, Image.DecompressionBombError) as exc:
        parser.error(f"Не удалось прочитать изображение {args.image}: {exc}")

    model = keras.models.load_model(MODEL_PATH, compile=False)
    probabilities = model.predict(image, verbose=0)[0]
    top3 = np.argsort(-probabilities)[:3]
    digit = int(top3[0])
    print(f"Предсказанная цифра: {digit}")
    print("Три лучших класса:", ", ".join(f"{i}: {probabilities[i]:.2%}" for i in top3))
    if args.label is not None:
        result = "верно" if digit == args.label else "ошибка"
        print(f"Истинная метка: {args.label}; результат: {result}")


if __name__ == "__main__":
    main()

"""Train and use a CNN that recognises GTSRB plus custom traffic signs."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import matplotlib

# Saving charts must also work on machines without a working Tk installation.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split


EPOCHS = 10
IMG_WIDTH = 30
IMG_HEIGHT = 30
TEST_SIZE = 0.4
RANDOM_SEED = 42
DEFAULT_CONFIDENCE_THRESHOLD = 0.60
IMAGE_EXTENSIONS = {".ppm", ".png", ".jpg", ".jpeg", ".bmp", ".webp"}
DEFAULT_MODEL_PATH = Path("trafficsign_model.keras")
EXTERNAL_IMAGES_DIR = Path("external_images")


def configure_console_utf8() -> None:
    """Allow Vietnamese text to render in Windows terminals."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")

# Official GTSRB class order (0-42), followed by project-specific classes.
CLASS_NAMES = (
    "Speed limit (20 km/h)", "Speed limit (30 km/h)",
    "Speed limit (50 km/h)", "Speed limit (60 km/h)",
    "Speed limit (70 km/h)", "Speed limit (80 km/h)",
    "End of speed limit (80 km/h)", "Speed limit (100 km/h)",
    "Speed limit (120 km/h)", "No passing",
    "No passing for vehicles over 3.5 t", "Right-of-way at next intersection",
    "Priority road", "Yield", "Stop", "No vehicles",
    "Vehicles over 3.5 t prohibited", "No entry", "General caution",
    "Dangerous curve to the left", "Dangerous curve to the right",
    "Double curve", "Bumpy road", "Slippery road",
    "Road narrows on the right", "Road work", "Traffic signals",
    "Pedestrians", "Children crossing", "Bicycles crossing",
    "Beware of ice/snow", "Wild animals crossing",
    "End of all speed and passing limits", "Turn right ahead",
    "Turn left ahead", "Ahead only", "Go straight or right",
    "Go straight or left", "Keep right", "Keep left",
    "Roundabout mandatory", "End of no passing",
    "End of no passing for vehicles over 3.5 t",
    "No right turn",
    # Vietnamese classes imported from archive.zip.
    "[VN] Pedestrian Crossing", "[VN] Equal-level Intersection",
    "[VN] No Entry", "[VN] Right Turn Only", "[VN] Intersection",
    "[VN] Intersection with a non-priority road",
    "[VN] Danger zone on the left", "[VN] No Left Turn", "[VN] Bus Stop",
    "[VN] Roundabout", "[VN] No Stopping and No Parking",
    "[VN] U-Turn Allowed", "[VN] Lane Allocation", "[VN] Slow Down",
    "[VN] No Trucks Allowed", "[VN] Narrow Road on the Right",
    "[VN] Height Limit", "[VN] No U-Turn",
    "[VN] No Passenger Cars and Trucks", "[VN] No U-Turn and No Right Turn",
    "[VN] No Cars Allowed", "[VN] Narrow Road on the Left",
    "[VN] Uneven Road", "[VN] No Two or Three-wheeled Vehicles",
    "[VN] Customs Checkpoint", "[VN] Motorcycles Only",
    "[VN] Obstacle on the Road", "[VN] Children Present",
    "[VN] Trucks and Containers", "[VN] No Motorcycles Allowed",
    "[VN] Trucks Only", "[VN] Road with Surveillance Camera",
    "[VN] Double curve first to right",
    "[VN] No Containers Allowed", "[VN] No Left or Right Turn",
    "[VN] No Straight and Right Turn", "[VN] Intersection with T-Junction",
    "[VN] Speed limit (50 km/h)", "[VN] Speed limit (60 km/h)",
    "[VN] Speed limit (80 km/h)", "[VN] Speed limit (40 km/h)",
    "[VN] Left Turn Only", "[VN] Low Clearance", "[VN] Other Danger",
    "[VN] One-way Street", "[VN] No Parking", "[VN] No U-Turn for Cars",
    "[VN] Level Crossing with Barriers", "[VN] No U-Turn and No Left Turn",
    "[VN] Danger zone on the right", "[VN] Obstacle ahead - pass on the right",
)
NUM_CATEGORIES = len(CLASS_NAMES)

# Vietnamese display names in exactly the same class-ID order as CLASS_NAMES.
CLASS_NAMES_VI = (
    "Giới hạn tốc độ (20 km/h)", "Giới hạn tốc độ (30 km/h)",
    "Giới hạn tốc độ (50 km/h)", "Giới hạn tốc độ (60 km/h)",
    "Giới hạn tốc độ (70 km/h)", "Giới hạn tốc độ (80 km/h)",
    "Hết giới hạn tốc độ (80 km/h)", "Giới hạn tốc độ (100 km/h)",
    "Giới hạn tốc độ (120 km/h)", "Cấm vượt",
    "Cấm xe trên 3,5 tấn vượt", "Quyền ưu tiên tại giao lộ tiếp theo",
    "Đường ưu tiên", "Nhường đường", "Dừng lại", "Cấm phương tiện",
    "Cấm xe trên 3,5 tấn", "Cấm đi ngược chiều", "Nguy hiểm khác",
    "Chỗ ngoặt nguy hiểm bên trái", "Chỗ ngoặt nguy hiểm bên phải",
    "Nhiều chỗ ngoặt nguy hiểm", "Đường gồ ghề", "Đường trơn",
    "Đường bị thu hẹp bên phải", "Công trường", "Đèn tín hiệu",
    "Người đi bộ", "Trẻ em", "Xe đạp", "Cẩn thận băng tuyết",
    "Động vật hoang dã", "Hết mọi giới hạn tốc độ và cấm vượt",
    "Chỉ được rẽ phải", "Chỉ được rẽ trái", "Chỉ được đi thẳng",
    "Chỉ được đi thẳng hoặc rẽ phải", "Chỉ được đi thẳng hoặc rẽ trái",
    "Đi bên phải", "Đi bên trái", "Vòng xuyến", "Hết cấm vượt",
    "Hết cấm vượt đối với xe trên 3,5 tấn", "Cấm rẽ phải",
    "Đường người đi bộ cắt ngang", "Đường giao nhau đồng cấp",
    "Cấm đi ngược chiều", "Phải đi vòng sang bên phải",
    "Giao nhau với đường đồng cấp", "Giao nhau với đường không ưu tiên",
    "Chỗ ngoặt nguy hiểm bên trái", "Cấm rẽ trái", "Bến xe buýt",
    "Nơi giao nhau chạy theo vòng xuyến", "Cấm dừng và đỗ xe",
    "Chỗ quay xe", "Biển gộp làn đường theo phương tiện", "Đi chậm",
    "Cấm xe tải", "Đường bị thu hẹp bên phải", "Giới hạn chiều cao",
    "Cấm quay đầu", "Cấm ô tô khách và ô tô tải",
    "Cấm rẽ phải và quay đầu", "Cấm ô tô", "Đường bị thu hẹp bên trái",
    "Gồ giảm tốc phía trước", "Cấm xe hai và ba bánh", "Trạm kiểm tra",
    "Chỉ dành cho xe máy", "Chướng ngại vật phía trước", "Trẻ em",
    "Xe tải và xe công trình", "Cấm mô tô và xe máy",
    "Chỉ dành cho xe tải", "Đường có camera giám sát",
    "Nhiều chỗ ngoặt liên tiếp, chỗ đầu tiên sang phải",
    "Cấm xe sơ-mi rơ-moóc", "Cấm rẽ trái và phải",
    "Cấm đi thẳng và rẽ phải", "Đường giao nhau chữ T bên trái",
    "Giới hạn tốc độ (50 km/h)", "Giới hạn tốc độ (60 km/h)",
    "Giới hạn tốc độ (80 km/h)", "Giới hạn tốc độ (40 km/h)",
    "Chỉ được rẽ trái", "Chiều cao tĩnh không thực tế", "Nguy hiểm khác",
    "Đường một chiều", "Cấm đỗ xe", "Cấm ô tô quay đầu",
    "Giao nhau với đường sắt có rào chắn", "Cấm rẽ trái và quay đầu",
    "Chỗ ngoặt nguy hiểm bên phải",
    "Chú ý chướng ngại vật - vòng tránh sang bên phải",
)

if len(CLASS_NAMES_VI) != NUM_CATEGORIES:
    raise RuntimeError("Vietnamese class-name list does not match model classes")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a traffic-sign CNN and/or classify an external image."
    )
    parser.add_argument(
        "data_directory", nargs="?", default="gtsrb",
        help=f"directory containing class folders 0..{NUM_CATEGORIES - 1} (default: gtsrb)",
    )
    parser.add_argument(
        "model_output", nargs="?", default="trafficsign_model.keras",
        help="path used to save the trained model",
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--test-size", type=float, default=TEST_SIZE)
    parser.add_argument(
        "--plot", default="training_history.png",
        help="output path for the accuracy/loss chart",
    )
    parser.add_argument(
        "--predict", metavar="IMAGE",
        help="classify this external image after training",
    )
    parser.add_argument(
        "--load-model", metavar="MODEL",
        help="skip training and classify --predict using an existing model",
    )
    parser.add_argument(
        "--show", action="store_true",
        help="display the external image and prediction in a window",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=DEFAULT_CONFIDENCE_THRESHOLD,
        help="return Unknown below this confidence (default: 0.60)",
    )
    args = parser.parse_args()

    if args.epochs <= 0:
        parser.error("--epochs must be greater than 0")
    if not 0 < args.test_size < 1:
        parser.error("--test-size must be between 0 and 1")
    if args.load_model and not args.predict:
        parser.error("--load-model requires --predict IMAGE")
    if not 0 <= args.confidence_threshold <= 1:
        parser.error("--confidence-threshold must be between 0 and 1")
    return args


def read_image(path: Path) -> np.ndarray | None:
    """Read an image, including paths containing Unicode characters on Windows."""
    try:
        encoded = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def load_data(data_dir: str | Path) -> tuple[list[np.ndarray], list[int]]:
    """Load and resize images from every configured class directory."""
    data_path = Path(data_dir)
    if not data_path.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_path}")

    missing = [str(category) for category in range(NUM_CATEGORIES)
               if not (data_path / str(category)).is_dir()]
    if missing:
        raise ValueError("Missing category directories: " + ", ".join(missing))

    images: list[np.ndarray] = []
    labels: list[int] = []
    skipped = 0

    for category in range(NUM_CATEGORIES):
        category_dir = data_path / str(category)
        files = sorted(
            path for path in category_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not files:
            raise ValueError(f"Category {category} contains no supported images")

        for image_path in files:
            image = read_image(image_path)
            if image is None:
                skipped += 1
                print(f"Warning: cannot read {image_path}", file=sys.stderr)
                continue
            image = cv2.resize(
                image, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_AREA
            )
            images.append(image)
            labels.append(category)

    if not images:
        raise ValueError(f"No readable images found in {data_path}")
    print(f"Loaded {len(images):,} images ({skipped} skipped).")
    return images, labels


def get_model() -> tf.keras.Model:
    """Build and compile a CNN with lightweight real-world augmentation."""
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
            tf.keras.layers.Rescaling(1.0 / 255),
            tf.keras.layers.RandomRotation(0.08, fill_mode="nearest"),
            tf.keras.layers.RandomTranslation(0.08, 0.08, fill_mode="nearest"),
            tf.keras.layers.RandomZoom(0.10, fill_mode="nearest"),
            tf.keras.layers.RandomContrast(0.15),
            tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Conv2D(32, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Dropout(0.20),
            tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Conv2D(64, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Dropout(0.25),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.50),
            tf.keras.layers.Dense(NUM_CATEGORIES, activation="softmax"),
        ],
        name="gtsrb_cnn",
    )
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_history(history: tf.keras.callbacks.History, output_path: str | Path) -> None:
    """Save training/validation accuracy and loss in one figure."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    values = history.history
    epochs = range(1, len(values["loss"]) + 1)

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, values["accuracy"], label="Training")
    axes[0].plot(epochs, values["val_accuracy"], label="Validation")
    axes[0].set(title="Model accuracy", xlabel="Epoch", ylabel="Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(epochs, values["loss"], label="Training")
    axes[1].plot(epochs, values["val_loss"], label="Validation")
    axes[1].set(title="Model loss", xlabel="Epoch", ylabel="Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(figure)
    print(f"Training chart saved to {output}.")


def predict_image(
    model: tf.keras.Model,
    image_path: str | Path,
    show: bool = False,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> tuple[int, float]:
    """Classify one external image and print the three most likely classes."""
    configure_console_utf8()
    path = Path(image_path)
    image = read_image(path)
    if image is None:
        raise FileNotFoundError(f"Cannot read prediction image: {path}")

    resized = cv2.resize(
        image, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_AREA
    )
    probabilities = model.predict(np.expand_dims(resized, axis=0), verbose=0)[0]
    if len(probabilities) > len(CLASS_NAMES):
        raise ValueError(
            f"Model has {len(probabilities)} outputs but only "
            f"{len(CLASS_NAMES)} class names are configured"
        )
    top_indices = np.argsort(probabilities)[-3:][::-1]

    print(f"\nKết quả dự đoán cho {path}:")
    for rank, index in enumerate(top_indices, start=1):
        print(
            f"  {rank}. [{index:02d}] {CLASS_NAMES_VI[index]}: "
            f"{probabilities[index]:.2%}"
        )

    best = int(top_indices[0])
    confidence = float(probabilities[best])
    accepted = confidence >= confidence_threshold
    result_name = CLASS_NAMES_VI[best] if accepted else "Không xác định / độ tin cậy thấp"
    if not accepted:
        print(
            f"  => Không xác định: độ tin cậy cao nhất {confidence:.2%} thấp hơn "
            f"ngưỡng {confidence_threshold:.0%}."
        )
    if show:
        title = f"{result_name} ({confidence:.2%})"
        cv2.imshow(title, image)
        print("Nhấn phím bất kỳ trong cửa sổ ảnh để đóng.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return (best if accepted else -1), confidence


def train(args: argparse.Namespace) -> tf.keras.Model:
    """Load data, train/evaluate the CNN, save its chart and model."""
    tf.keras.utils.set_random_seed(RANDOM_SEED)
    images, labels = load_data(args.data_directory)
    x = np.asarray(images, dtype=np.uint8)
    y_labels = np.asarray(labels, dtype=np.int32)

    x_train, x_test, labels_train, labels_test = train_test_split(
        x,
        y_labels,
        test_size=args.test_size,
        random_state=RANDOM_SEED,
        stratify=y_labels,
    )
    y_train = tf.keras.utils.to_categorical(labels_train, NUM_CATEGORIES)
    y_test = tf.keras.utils.to_categorical(labels_test, NUM_CATEGORIES)

    model = get_model()
    model.summary()
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_test, y_test),
        epochs=args.epochs,
        batch_size=64,
        verbose=2,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=3, restore_best_weights=True
            )
        ],
    )

    loss, accuracy = model.evaluate(x_test, y_test, verbose=2)
    print(f"Test loss: {loss:.4f} | Test accuracy: {accuracy:.2%}")

    model_path = Path(args.model_output)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    print(f"Model saved to {model_path}.")
    plot_history(history, args.plot)
    return model


def choose_image() -> Path | None:
    """Open a native file picker and return the image selected by the user."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError as error:
        raise RuntimeError(
            "Tkinter is unavailable. Install a Python build with Tk support."
        ) from error

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    initial_directory = (
        EXTERNAL_IMAGES_DIR.resolve()
        if EXTERNAL_IMAGES_DIR.is_dir()
        else Path.cwd()
    )
    selected = filedialog.askopenfilename(
        parent=root,
        title="Choose a traffic-sign image",
        initialdir=initial_directory,
        filetypes=[
            ("Image files", "*.jpg *.jpeg *.png *.ppm *.bmp *.webp"),
            ("All files", "*.*"),
        ],
    )
    root.destroy()
    return Path(selected) if selected else None


def run_quick_prediction() -> None:
    """Let the user choose an image and classify it with the default model."""
    if not DEFAULT_MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model file not found: {DEFAULT_MODEL_PATH}. Train the model first."
        )

    image_path = choose_image()
    if image_path is None:
        print("No image selected. Exiting.")
        return

    print(f"Selected image: {image_path}")
    print(f"Loading model from {DEFAULT_MODEL_PATH}...")
    model = tf.keras.models.load_model(DEFAULT_MODEL_PATH)
    predict_image(model, image_path, show=True)


def main() -> None:
    configure_console_utf8()
    try:
        # Clicking Run in an IDE supplies no command-line arguments.
        if len(sys.argv) == 1:
            run_quick_prediction()
            return

        args = parse_args()
        if args.load_model:
            model_path = Path(args.load_model)
            if not model_path.is_file():
                raise FileNotFoundError(f"Model file not found: {model_path}")
            print(f"Loading model from {model_path}...")
            model = tf.keras.models.load_model(model_path)
        else:
            model = train(args)

        if args.predict:
            predict_image(
                model,
                args.predict,
                args.show,
                args.confidence_threshold,
            )
    except (FileNotFoundError, RuntimeError, ValueError, OSError) as error:
        sys.exit(f"Error: {error}")


if __name__ == "__main__":
    main()

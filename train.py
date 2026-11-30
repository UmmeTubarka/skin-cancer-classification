import json
import random
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")                      # save plots to files, don't open windows
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf

SEED = 42
IMG_SIZE = (224, 224)
BATCH_SIZE = 8
EPOCHS_HEAD = 25
EPOCHS_FINE = 25
VAL_SPLIT = 0.2
USE_PRETRAINED = True          # False = small CNN from scratch (use if there is no internet)

random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)

# ---- Your dataset folders ----
MELANOMA_PATH = r"C:\Users\Hp\OneDrive\Desktop\skincancer\Melanoma"
BASAL_CELL_CARCINOMA_PATH = r"C:\Users\Hp\OneDrive\Desktop\skincancer\Basal Cell Carcinoma"
DERMATOFIBROMA_PATH = r"C:\Users\Hp\OneDrive\Desktop\skincancer\Dermatofibroma"

# Saved next to train.py, where app.py expects it
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_PATHS = {
    "Melanoma": MELANOMA_PATH,
    "Basal Cell Carcinoma": BASAL_CELL_CARCINOMA_PATH,
    "Dermatofibroma": DERMATOFIBROMA_PATH,
}
VALID_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".jfif", ".webp"}

for name, p in CLASS_PATHS.items():
    if not Path(p).is_dir():
        raise FileNotFoundError(f"Folder for '{name}' not found: {p}")

# ---- Load images ----
class_names = list(CLASS_PATHS.keys())
num_classes = len(class_names)
X, y, paths = [], [], []
for idx, (cname, folder) in enumerate(CLASS_PATHS.items()):
    for f in sorted(Path(folder).iterdir()):
        if f.suffix.lower() not in VALID_EXT:
            continue
        try:
            img = Image.open(f).convert("RGB").resize(IMG_SIZE, Image.BILINEAR)
        except Exception as e:
            print("Skip:", f.name, e)
            continue
        X.append(np.asarray(img, dtype=np.float32))
        y.append(idx)
        paths.append(str(f))

if not X:
    raise RuntimeError("No images were loaded - please check your paths.")
X, y = np.stack(X), np.array(y)
print(f"{len(X)} images, {num_classes} classes: {class_names}")
print("Per class:", dict(zip(class_names, np.bincount(y, minlength=num_classes).tolist())))

# ---- Stratified split ----
idx_train, idx_val = train_test_split(np.arange(len(X)), test_size=VAL_SPLIT,
                                      stratify=y, random_state=SEED)
X_train, y_train = X[idx_train], y[idx_train]
X_val, y_val = X[idx_val], y[idx_val]
print("Train:", len(X_train), "| Val:", len(X_val))

train_ds = (tf.data.Dataset.from_tensor_slices((X_train, y_train))
            .shuffle(len(X_train), seed=SEED).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE))
val_ds = (tf.data.Dataset.from_tensor_slices((X_val, y_val))
          .batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE))

cw = compute_class_weight("balanced", classes=np.arange(num_classes), y=y_train)
class_weight = {i: float(w) for i, w in enumerate(cw)}

# ---- Model ----
augment = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),
    tf.keras.layers.RandomRotation(0.25),
    tf.keras.layers.RandomZoom(0.2),
    tf.keras.layers.RandomTranslation(0.1, 0.1),
    tf.keras.layers.RandomContrast(0.2),
    tf.keras.layers.RandomBrightness(0.15, value_range=(0, 255)),
], name="augmentation")


def build_pretrained():
    base = tf.keras.applications.MobileNetV2(input_shape=IMG_SIZE + (3,), include_top=False,
                                             weights="imagenet")
    base.trainable = False
    inp = tf.keras.layers.Input(shape=IMG_SIZE + (3,))
    x = augment(inp)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(64, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-3))(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    out = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.models.Model(inp, out, name="skin_mobilenetv2"), base


def build_scratch():
    inp = tf.keras.layers.Input(shape=IMG_SIZE + (3,))
    x = augment(inp)
    x = tf.keras.layers.Rescaling(1. / 255)(x)
    for f in (16, 32, 64):
        x = tf.keras.layers.Conv2D(f, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    out = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.models.Model(inp, out, name="skin_cnn_scratch"), None


try:
    if not USE_PRETRAINED:
        raise RuntimeError("scratch mode")
    model, base = build_pretrained()
except Exception as e:
    print("Could not load pretrained weights ->", e, "\nFalling back to a CNN trained from scratch.")
    model, base = build_scratch()


def compile_model(lr):
    model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])


def make_callbacks():
    return [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7),
    ]


# ---- Phase 1: train the head ----
compile_model(1e-3)
hist1 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_HEAD,
                  class_weight=class_weight, callbacks=make_callbacks(), verbose=2)
histories = [hist1.history]

# ---- Phase 2: fine-tune ----
if base is not None:
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    compile_model(1e-5)
    hist2 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_FINE,
                      class_weight=class_weight, callbacks=make_callbacks(), verbose=2)
    histories.append(hist2.history)

# ---- Training curves ----
def cat(key):
    return sum((h[key] for h in histories), [])


fig, ax = plt.subplots(1, 2, figsize=(14, 5))
for a, (k, title) in zip(ax, [("accuracy", "Accuracy"), ("loss", "Loss")]):
    a.plot(cat(k), label=f"Train {title}")
    a.plot(cat("val_" + k), label=f"Val {title}")
    if base is not None:
        a.axvline(len(histories[0][k]) - 1, color="gray", ls="--", label="Fine-tuning start")
    a.set_title(f"Training vs Validation {title}"); a.set_xlabel("Epoch"); a.legend()
plt.tight_layout(); plt.savefig(OUTPUT_DIR / "training_curves.png", dpi=150); plt.close()

# ---- Evaluation ----
val_loss, val_acc = model.evaluate(val_ds, verbose=0)
print(f"\nValidation accuracy: {val_acc * 100:.2f}% | loss: {val_loss:.4f}")
probs = model.predict(X_val, verbose=0)
y_pred = probs.argmax(1)
print("\n", classification_report(y_val, y_pred, target_names=class_names, zero_division=0))

cm = confusion_matrix(y_val, y_pred, labels=range(num_classes))
ConfusionMatrixDisplay(cm, display_labels=class_names).plot(cmap="Blues", xticks_rotation=20)
plt.title("Confusion Matrix (Validation)"); plt.tight_layout()
plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150); plt.close()

# ---- Save model + labels (app.py reads these two files) ----
model.save(OUTPUT_DIR / "skin_cancer_model.keras")
(OUTPUT_DIR / "class_names.json").write_text(json.dumps(class_names, indent=2))
print("Saved model to:", OUTPUT_DIR)

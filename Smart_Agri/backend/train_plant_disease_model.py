from pathlib import Path

import tensorflow as tf


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = (
    BASE_DIR
    / "data"
    / "plant-village dataset"
    / "plantvillage dataset"
    / "color"
)
MODEL_PATH = BASE_DIR / "model" / "plant_disease_prediction_model.h5"
CLASS_NAMES_PATH = BASE_DIR / "model" / "plant_disease_class_names.txt"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
VALIDATION_SPLIT = 0.2
SEED = 42
EPOCHS = 10


def normalize_images(images, labels):
    return tf.cast(images, tf.float32) / 255.0, labels


def main():
    if not DATASET_DIR.is_dir():
        raise SystemExit(
            "PlantVillage dataset not found. Extract its class folders to:\n"
            f"  {DATASET_DIR}"
        )

    train_dataset = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR,
        validation_split=VALIDATION_SPLIT,
        subset="training",
        seed=SEED,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
    )
    validation_dataset = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR,
        validation_split=VALIDATION_SPLIT,
        subset="validation",
        seed=SEED,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
    )

    class_names = train_dataset.class_names
    if len(class_names) < 2:
        raise SystemExit(
            f"Expected at least 2 disease class folders; found {len(class_names)}."
        )
    if class_names != validation_dataset.class_names:
        raise SystemExit("Training and validation class orders do not match.")

    autotune = tf.data.AUTOTUNE
    train_dataset = (
        train_dataset.map(normalize_images, num_parallel_calls=autotune)
        .prefetch(autotune)
    )
    validation_dataset = (
        validation_dataset.map(normalize_images, num_parallel_calls=autotune)
        .prefetch(autotune)
    )

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3))
    x = tf.keras.layers.RandomFlip("horizontal")(inputs)
    x = tf.keras.layers.RandomRotation(0.05)(x)
    x = tf.keras.layers.Rescaling(2.0, offset=-1.0)(x)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(len(class_names), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=3,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=MODEL_PATH,
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
        ),
    ]

    model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=EPOCHS,
        callbacks=callbacks,
    )
    model.save(MODEL_PATH)
    CLASS_NAMES_PATH.write_text("\n".join(class_names) + "\n", encoding="utf-8")

    print(f"Trained model saved to: {MODEL_PATH}")
    print(f"Class names saved to: {CLASS_NAMES_PATH}")
    print(f"Number of classes: {len(class_names)}")


if __name__ == "__main__":
    main()

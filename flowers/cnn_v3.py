#!/usr/bin/env python
# # Petals to the Metal - flowers on CPU
#
# **Abdullah Abdel-karim**
#
# 104 flower classes, about 12,700 training photos, given as tfrecords. The
# competition is built for TPUs; this notebook runs on the CPU machine a
# verified-free Kaggle account gets, so it downsamples to 96x96 and trains a
# small convolutional network from scratch. There are no pretrained weights
# here because notebooks on this account cannot use the internet yet.
#
# A from-scratch model on 104 fine-grained classes is a modest model. That is
# the honest expectation, and the number it prints on the validation split is
# the number that matters, not the training accuracy.

import glob
import json
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf


def data_dir(slug):
    for sample in sorted(Path("/kaggle/input").rglob("sample_submission.csv")):
        if slug in str(sample):
            return sample.parent
    for sample in sorted(Path("/kaggle/input").rglob("sample_submission.csv")):
        return sample.parent
    raise FileNotFoundError("competition data not found")


IMG = 64
NUM_CLASSES = 104
AUTOTUNE = tf.data.AUTOTUNE


def run():
    tf.random.set_seed(42)
    np.random.seed(42)
    DATA = data_dir("tpu-getting-started")
    print("data folder:", DATA, flush=True)
    base = DATA / "tfrecords-jpeg-192x192"
    train_files = sorted(glob.glob(str(base / "train" / "*.tfrec")))
    val_files = sorted(glob.glob(str(base / "val" / "*.tfrec")))
    test_files = sorted(glob.glob(str(base / "test" / "*.tfrec")))
    print("files train/val/test:", len(train_files), len(val_files), len(test_files), flush=True)

    def decode(example, labeled=True):
        feat = {"image": tf.io.FixedLenFeature([], tf.string)}
        if labeled:
            feat["class"] = tf.io.FixedLenFeature([], tf.int64)
        else:
            feat["id"] = tf.io.FixedLenFeature([], tf.string)
        ex = tf.io.parse_single_example(example, feat)
        img = tf.image.decode_jpeg(ex["image"], channels=3)
        img = tf.image.resize(img, [IMG, IMG])
        img = tf.cast(img, tf.float32) / 255.0
        if labeled:
            return img, ex["class"]
        return img, ex["id"]

    def dataset(files, labeled=True, training=False, batch=64):
        ds = tf.data.TFRecordDataset(files, num_parallel_reads=AUTOTUNE)
        ds = ds.map(lambda x: decode(x, labeled), num_parallel_calls=AUTOTUNE)
        if training:
            ds = ds.shuffle(2000).repeat()
        return ds.batch(batch).prefetch(AUTOTUNE)

    ds_train = dataset(train_files, True, True)
    ds_val = dataset(val_files, True, False)
    ds_test = dataset(test_files, False, False)

    augment = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomContrast(0.1),
        tf.keras.layers.RandomZoom(0.1),
    ])

    model = tf.keras.Sequential([
        tf.keras.layers.Input((IMG, IMG, 3)),
        augment,
        tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(192, 3, padding="same", activation="relu"),
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(NUM_CLASSES, activation="softmax"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["sparse_categorical_accuracy"])
    model.summary()

    steps = 100
    history = model.fit(ds_train, steps_per_epoch=steps, epochs=20,
                        validation_data=ds_val, verbose=2)
    import json as _json
    Path("/kaggle/working/metrics.json").write_text(_json.dumps(
        {k: [float(x) for x in v] for k, v in history.history.items()}))
    print("history:", history.history, flush=True)

    val = model.evaluate(ds_val, verbose=0)
    print("validation loss / accuracy:", val, flush=True)

    # Predictions must be joined back by id. The test tfrecords and the sample
    # submission are not in the same order, and a positional assignment scores
    # chance no matter how good the model is.
    test_ids = []
    images = []
    for imgs, ids in ds_test:
        images.append(imgs.numpy())
        test_ids.extend([i.decode() for i in ids.numpy()])
    images = np.concatenate(images, axis=0)
    probs = model.predict(images, verbose=0)
    pred = probs.argmax(1)
    pred_df = pd.DataFrame({"id": test_ids, "label": pred})
    print("predictions", len(pred_df), "unique ids", pred_df["id"].nunique(), flush=True)
    sub = pd.read_csv(DATA / "sample_submission.csv")
    merged = sub[["id"]].merge(pred_df, on="id", how="left")
    missing = int(merged["label"].isna().sum())
    print("rows", len(merged), "missing after join", missing, flush=True)
    if missing:
        merged["label"] = merged["label"].fillna(pred_df["label"].mode()[0]).astype(int)
    merged["label"] = merged["label"].astype(int)
    merged.to_csv("/kaggle/working/submission.csv", index=False)
    print("wrote submission.csv", np.bincount(merged["label"].values)[:10], flush=True)


if __name__ == "__main__":
    try:
        run()
    except Exception:
        Path("/kaggle/working/error.txt").write_text(traceback.format_exc())
        raise

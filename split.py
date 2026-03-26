import os
import shutil
import random

train_dir = "dataset/train"
val_dir = "dataset/validation"

classes = os.listdir(train_dir)

for cls in classes:
    os.makedirs(os.path.join(val_dir, cls), exist_ok=True)
    images = os.listdir(os.path.join(train_dir, cls))
    random.shuffle(images)

    split = int(0.2 * len(images))
    val_images = images[:split]

    for img in val_images:
        src = os.path.join(train_dir, cls, img)
        dst = os.path.join(val_dir, cls, img)
        shutil.move(src, dst)

print("Validation data created")
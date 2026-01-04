print("🚀 Training started...")

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from model import create_model

IMG_SIZE = 32
BATCH_SIZE = 32
EPOCHS = 3   # pehle kam rakhenge

train_dir = "dataset/Dataset/final_train"
test_dir  = "dataset/Dataset/final_test"

print("📂 Loading dataset...")

datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_data = datagen.flow_from_directory(
    train_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    subset="training"
)

val_data = datagen.flow_from_directory(
    train_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    subset="validation"
)

print("🧠 Creating model...")

model = create_model(train_data.num_classes)

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

print("🔥 Model training in progress...")
model.fit(train_data, validation_data=val_data, epochs=EPOCHS)

model.save("traffic_sign_model.h5")
print("✅ Model saved successfully")

train_dir = "dataset/Dataset/final_train"
test_dir  = "dataset/Dataset/final_test"

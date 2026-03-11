import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
import os

# --- CONFIGURATION ---
DATASET_DIR = "dataset/train"
MODEL_SAVE_PATH = "model/food_classifier.h5"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 20  # Configurable
LEARNING_RATE = 0.0001
SEED = 42

# Ensure reproducible TF behavior where possible
tf.random.set_seed(SEED)

def train_model():
    print("="*50)
    print("STARTING CNN TRAINING WITH MOBILENETV2")
    print("="*50)

    # 1. Check for images
    if not os.path.exists(DATASET_DIR):
        print(f"[ERROR] Dataset directory '{DATASET_DIR}' not found.")
        return

    classes = [d for d in os.listdir(DATASET_DIR) if os.path.isdir(os.path.join(DATASET_DIR, d))]
    if not classes:
        print(f"[ERROR] No class folders found in '{DATASET_DIR}'. Please add images.")
        return
    
    total_images = sum([len(files) for r, d, files in os.walk(DATASET_DIR)])
    if total_images == 0:
        print(f"[ERROR] No images found in '{DATASET_DIR}'. Please add images to the class folders.")
        print("   Required structure:")
        print("   dataset/train/")
        print("       ├── Tomato/ (put images here)")
        print("       ├── Green_Chilli/ (put images here)")
        print("       └── ...")
        return
        
    print(f"[INFO] Found {len(classes)} classes: {classes}")
    print(f"[INFO] Found {total_images} total images.")

    # 2. Data Augmentation
    print("\nPreparing Data Generators...")
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        validation_split=0.2 # 80% Train, 20% Validation
    )

    train_generator = train_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training'
    )

    validation_generator = train_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation'
    )

    # 3. Build Model (Transfer Learning)
    print("\nBuilding MobileNetV2 Model...")
    base_model = MobileNetV2(input_shape=IMG_SIZE + (3,), include_top=False, weights='imagenet')
    base_model.trainable = False # Freeze base layers

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.5)(x)
    predictions = Dense(len(classes), activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=predictions)

    model.compile(optimizer=Adam(learning_rate=LEARNING_RATE),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    # 4. Train
    print(f"\nTraining for {EPOCHS} epochs...")
    
    # Calculate steps explicitly
    steps_per_epoch = train_generator.samples // BATCH_SIZE
    validation_steps = validation_generator.samples // BATCH_SIZE
    
    # Ensure at least 1 step if data exists but less than batch size
    if steps_per_epoch == 0: steps_per_epoch = 1
    if validation_steps == 0: validation_steps = 1
    
    # Save Class Indices
    import json
    class_indices = train_generator.class_indices
    indices_path = os.path.join(os.path.dirname(MODEL_SAVE_PATH), "class_indices.json")
    with open(indices_path, 'w') as f:
        json.dump(class_indices, f)
    print(f"Class indices saved to {indices_path}")

    history = model.fit(
        train_generator,
        steps_per_epoch=steps_per_epoch,
        validation_data=validation_generator,
        validation_steps=validation_steps,
        epochs=EPOCHS
    )

    # 5. Save
    print(f"\nSaving model to {MODEL_SAVE_PATH}...")
    # Ensure the directory for the model exists
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    model.save(MODEL_SAVE_PATH)
    print("Model saved successfully!")
    
    # 6. Final Stats
    val_acc = history.history['val_accuracy'][-1]
    print(f"\nFinal Validation Accuracy: {val_acc*100:.2f}%")
    print("="*50)

if __name__ == "__main__":
    train_model()

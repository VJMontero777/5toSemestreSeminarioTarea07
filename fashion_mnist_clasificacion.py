# =========================
# 1) IMPORTS Y SEMILLA
# =========================
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import confusion_matrix, classification_report
import itertools
np.random.seed(42)
tf.random.set_seed(42)

# =========================
# 2) CARGA Y EXPLORACIÓN
# =========================
from tensorflow.keras.datasets import fashion_mnist
(X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()

labels = ['T-shirt/top','Trouser','Pullover','Dress','Coat',
          'Sandal','Shirt','Sneaker','Bag','Ankle boot']

# Muestra rápida de 20 imágenes
plt.figure(figsize=(14,8))
for i in range(20):
    plt.subplot(4,5,i+1)
    plt.imshow(X_train[i], cmap='binary')
    plt.title(labels[y_train[i]], fontsize=9)
    plt.axis('off')
plt.tight_layout()
plt.show()

# =========================
# 3) NORMALIZACIÓN
# =========================
X_train = X_train/255.0
X_test  = X_test/255.0

# =========================
# 4) ARQUITECTURA DE LA RED
#    (como en el PDF, pero con mejoras: Dropout + BatchNorm)
# =========================
model = keras.Sequential([
    keras.layers.Flatten(input_shape=(28,28)),
    keras.layers.Dense(128, activation='relu'),
    keras.layers.BatchNormalization(),
    keras.layers.Dropout(0.2),
    keras.layers.Dense(10, activation='softmax')
])

# =========================
# 5) COMPILACIÓN
# =========================
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Callbacks “pro”
early = keras.callbacks.EarlyStopping(
    monitor='val_loss', patience=3, restore_best_weights=True)
lr_plateau = keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss', factor=0.5, patience=2, verbose=1)

# =========================
# 6) ENTRENAMIENTO
# =========================
hist = model.fit(
    X_train, y_train,
    epochs=15,
    batch_size=64,
    validation_split=0.1,
    callbacks=[early, lr_plateau],
    verbose=2
)

# Curvas de aprendizaje bonitas
plt.figure(figsize=(10,4))
plt.plot(hist.history['accuracy'], label='train_acc')
plt.plot(hist.history['val_accuracy'], label='val_acc')
plt.xlabel('Épocas'); plt.ylabel('Precisión'); plt.legend(); plt.grid(True); plt.show()

plt.figure(figsize=(10,4))
plt.plot(hist.history['loss'], label='train_loss')
plt.plot(hist.history['val_loss'], label='val_loss')
plt.xlabel('Épocas'); plt.ylabel('Pérdida'); plt.legend(); plt.grid(True); plt.show()

# =========================
# 7) EVALUACIÓN Y REPORTE
# =========================
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"Precisión en el conjunto de prueba: {test_acc:.4f}")

y_pred_probs = model.predict(X_test, verbose=0)
y_pred = np.argmax(y_pred_probs, axis=1)

# Matriz de confusión
cm = confusion_matrix(y_test, y_pred)

def plot_confusion_matrix(cm, classes, normalize=True):
    if normalize:
        cm = cm.astype('float')/cm.sum(axis=1, keepdims=True)
    plt.figure(figsize=(8,6))
    plt.imshow(cm, interpolation='nearest')
    plt.title('Matriz de confusión')
    plt.colorbar()
    ticks = np.arange(len(classes))
    plt.xticks(ticks, classes, rotation=45, ha='right')
    plt.yticks(ticks, classes)
    fmt = '.2f' if normalize else 'd'
    thresh = cm.max()/2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j], fmt),
                 horizontalalignment='center',
                 color='white' if cm[i, j] > thresh else 'black', fontsize=8)
    plt.ylabel('Etiqueta real'); plt.xlabel('Predicción'); plt.tight_layout(); plt.show()

plot_confusion_matrix(cm, labels)

# Reporte por clase
print(classification_report(y_test, y_pred, target_names=labels, digits=4))

# =========================
# 8) MUESTRA DE PREDICCIONES
# =========================
idx = np.random.choice(len(X_test), 12, replace=False)
plt.figure(figsize=(12,6))
for i, k in enumerate(idx, 1):
    plt.subplot(3,4,i)
    plt.imshow(X_test[k], cmap='binary')
    plt.title(f"Real: {labels[y_test[k]]}\nPred: {labels[y_pred[k]]}", fontsize=9)
    plt.axis('off')
plt.tight_layout()
plt.show()

import tensorflow as tf
import numpy as np
print('TensorFlow:', tf.__version__)
print('GPUs available:', tf.config.list_physical_devices('GPU'))

import os
base_dir = '/content/data'
splits = ['train','val','test']
classes = ['Plastic','Natural','Other','Clean']
for s in splits:
    for c in classes:
        os.makedirs(os.path.join(base_dir, s, c), exist_ok=True)
print('Folders created under', base_dir)

from google.colab import files
import shutil, os

uploaded = files.upload()
if not uploaded:
    print('No files uploaded.')
else:
    split = input('Enter split (train / val / test): ').strip()
    cls = input('Enter class (Plastic / Natural / Other / Clean): ').strip()
    valid_splits = ['train','val','test']
    valid_classes = ['Plastic','Natural','Other','Clean']
    if split not in valid_splits or cls not in valid_classes:
        print('Invalid split or class. Please run the cell again.')
    else:
        target_folder = os.path.join('/content/data', split, cls)
        for fname in uploaded.keys():
            src = fname
            dst = os.path.join(target_folder, fname)
            shutil.move(src, dst)
            print(f'Moved: {src} -> {dst}')

import os
base = '/content/data'
for split in ['train','val','test']:
    print('\n', split.upper())
    for c in ['Plastic','Natural','Other','Clean']:
        folder = os.path.join(base, split, c)
        n = len([f for f in os.listdir(folder) if os.path.isfile(os.path.join(folder,f))])
        print(f'  {c}: {n} images')

from tensorflow.keras.applications import MobileNetV2
IMG = 160
feature_extractor = MobileNetV2(weights='imagenet', include_top=False, pooling='avg', input_shape=(IMG,IMG,3))
feature_extractor.trainable = False
print('Feature extractor loaded. Output vector length =', feature_extractor.output_shape[1])

from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import numpy as np, os

def extract_feature_from_path(img_path):
    img = image.load_img(img_path, target_size=(IMG, IMG))
    arr = image.img_to_array(img)
    arr = np.expand_dims(arr, axis=0)
    arr = preprocess_input(arr)
    feat = feature_extractor.predict(arr)
    return feat[0]

import numpy as np, os
X = []
y = []
classes = ['Plastic','Natural','Other','Clean']
train_base = '/content/data/train'
for cls in classes:
    folder = os.path.join(train_base, cls)
    if os.path.exists(folder):
        for fname in os.listdir(folder):
            fpath = os.path.join(folder, fname)
            try:
                feat = extract_feature_from_path(fpath)
                X.append(feat)
                y.append(cls)
            except Exception as e:
                print('Skipping', fpath, 'error:', e)
X = np.array(X)
y = np.array(y)
print('Training features built — X shape:', X.shape, 'y shape:', y.shape)
np.save('/content/train_features.npy', X)
np.save('/content/train_labels.npy', y)
print('Saved train_features.npy and train_labels.npy')

from sklearn.neighbors import KNeighborsClassifier
import joblib, os

if X.shape[0] == 0:
    print('No training data found. Upload images to /content/data/train and run feature extraction again.')
else:
    knn = KNeighborsClassifier(n_neighbors=3)
    knn.fit(X, y)
    joblib.dump({'knn': knn, 'classes': list(sorted(set(y)))}, '/content/knn_mobilenet.joblib')
    print('Trained KNN saved to /content/knn_mobilenet.joblib')

from sklearn.metrics import accuracy_score, classification_report
X_test = []
y_test = []
test_base = '/content/data/test'
for cls in classes:
    folder = os.path.join(test_base, cls)
    if os.path.exists(folder):
        for fname in os.listdir(folder):
            fpath = os.path.join(folder, fname)
            try:
                feat = extract_feature_from_path(fpath)
                X_test.append(feat)
                y_test.append(cls)
            except Exception as e:
                print('skip', fpath, e)

if len(X_test) > 0:
    X_test = np.array(X_test)
    y_test = np.array(y_test)
    model_data = joblib.load('/content/knn_mobilenet.joblib')
    knn = model_data['knn']
    preds = knn.predict(X_test)
    print('Test accuracy:', accuracy_score(y_test, preds))
    print(classification_report(y_test, preds))
else:
    print('No test images found. Add files under /content/data/test and run again.')

import joblib, os
model_data = joblib.load('/content/knn_mobilenet.joblib')
knn = model_data['knn']

img_path = input('Enter path to test image (e.g. /content/data/test/Plastic/some.jpg): ').strip()
if not os.path.exists(img_path):
    print('File not found:', img_path)
else:
    feat = extract_feature_from_path(img_path)
    pred = knn.predict([feat])[0]
    probs = knn.predict_proba([feat])[0]
    print('Predicted class:', pred)
    print('Approx confidence (highest):', round(float(max(probs))*100,2),'%')
    print('Full class probs:', dict(zip(knn.classes_, probs)))
from google.colab import files, output
to_dl = []
for p in ['/content/knn_mobilenet.joblib','/content/train_features.npy','/content/train_labels.npy']:
    if os.path.exists(p):
        to_dl.append(p)
print('Files ready:', to_dl)
for f in to_dl:
    files.download(f)
print('If a file is large, you can download from the left Colab Files pane instead.')

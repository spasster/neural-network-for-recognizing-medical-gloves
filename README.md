# neural network for recognizing medical gloves

Convolutional neural network that classifies whether a hand wears a medical glove, with a live webcam demo. Written in 2021.

Dataset: [Medical Gloves Recognition Dataset (Kaggle)](https://www.kaggle.com/adityagupta008/medical-gloves-recognition-dataset)

## How it works

1. Loads images from the dataset folders, converts them to grayscale, resizes to 100x100 and normalizes. Saves the arrays as `data.npy` and `target.npy`.
2. Trains a Keras CNN: two Conv2D + ReLU + MaxPooling blocks, Flatten, Dropout 0.5, Dense 50, softmax with 2 classes (glove / no glove). Loss is binary cross-entropy, optimizer Adam, 20 epochs, best checkpoints saved by validation loss. 10% of the data is held out for testing.
3. Plots training and validation loss.
4. Runs the saved model on the webcam stream: an OpenCV Haar cascade (`haarcascade_palm.xml`) finds hands, the network labels each one as `Glove` (green box) or `No_Glove` (red box). Esc closes the window.

## Tech stack

Python, Keras, scikit-learn, OpenCV, NumPy, pandas, Matplotlib. The script is exported from a Jupyter notebook.

## Getting started

Download the dataset and put it in `gloves dataset/dataset`. Install the libraries and run the script. Paths in the script (the dataset folder, `model-015.model`, the Haar cascade file under an Anaconda path) are from the author's machine and need to be adjusted. `np_utils` requires an older Keras version.

## Structure

```
neural network for recognizing medical gloves.py   data prep, training, webcam demo
```

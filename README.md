# Digit Classifier (PyTorch)

A small neural network that recognizes handwritten digits (0-9). I built it to learn the basics of training and evaluating a neural network.

## Setup

- **Data:** `load_digits` from scikit-learn (8x8 images, 64 features). Inputs are divided by 16.
- **Split:** 70% train, 15% validation, 15% test (fixed seed).
- **Model:** fully connected network, 64 -> 128 -> 128 -> 10, with ReLU.
- **Training:** Adam (lr 0.001, weight decay 0.001), batch size 30, 60 epochs, seed 25.

## Files

- `dataset.py`: the dataset
- `model.py`: the model
- `dataloader.py`: the split and data loaders
- `train.py`: training, evaluation and `main`

Run with `py train.py`.

## Results

Test accuracy: **97.4%** (loss 0.0718). This is about the same as the validation accuracy, so the model works on new data too.

The confusion matrix shows 7 errors out of 269 images. There is no clear pattern: the only repeated mistake is a 5 predicted as 9 (twice).

## Conclusion

- Without regularization the model overfit. Weight decay of 0.001 helped; 0.01 was too strong.
- Normalizing the inputs made no clear difference.
- The validation and test sets are small (about 270 images), so small differences in accuracy are noise.
- A simple MLP gets about 97%. A CNN would likely do better.
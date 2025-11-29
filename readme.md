# Sexism Detection Multi-Task Learning Model

[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-Latest-red.svg)](https://keras.io/)

A deep learning model for detecting and categorizing sexist content in text using pre-trained GloVe word embeddings and bidirectional LSTM networks.

## Overview

This project implements a multi-task learning approach to:
- **Task A**: Binary classification of sexist vs. non-sexist text
- **Task B**: Multi-class categorization of sexism types (5 categories)

## 📊 Dataset

The model is trained on the EDOS (Explainable Detection of Online Sexism) dataset with the following structure:

- **Total samples**: 14,000
- **Training split**: 80% (11,200 samples)
- **Validation split**: 20% (2,800 samples)

### Label Categories

**Binary Labels (Task A)**:
- 1: Not sexist
- 0: Sexist

**Category Labels (Task B)**:
- 0: None
- 1: Threats
- 2: Derogation
- 3: Animosity
- 4: Prejudiced discussions

## 🏗️ Model Architecture

### Input Processing
- **Text Vectorization**: Maximum 20,000 tokens
- **Sequence Length**: 250 tokens (padded/truncated)
- **Embedding Dimension**: 128

### Network Structure
```
Input Layer (variable length sequences)
    ↓
Embedding Layer (128-dim)
    ↓
Bidirectional LSTM (64 units, return sequences)
    ↓
Bidirectional LSTM (64 units)
    ↓
    ├─→ Task A Output (Binary Classification - Sigmoid)
    └─→ Task B Output (Multi-class Classification - Softmax)
```

### Model Parameters
- **Total Parameters**: 2,757,761 (~10.52 MB)
- **Trainable Parameters**: 2,757,761
- **Optimizer**: Adam
- **Loss Functions**: 
  - Task A: Binary crossentropy
  - Task B: Categorical crossentropy

## 🔤 Pre-trained Embeddings

The model uses **GloVe (Global Vectors for Word Representation)** embeddings:
- **Version**: GloVe 6B
- **Dimension**: 100d
- **Vocabulary Size**: 400,000 words
- **Coverage**: 15,462 words matched (4,538 misses from dataset vocabulary)

## Installation

### Prerequisites
```bash
pip install numpy pandas keras tensorflow scikit-learn
```

### Download GloVe Embeddings
```bash
wget https://downloads.cs.stanford.edu/nlp/data/glove.6B.zip
unzip glove.6B.zip
```

## Usage

### Training the Model

```python
# Load and preprocess data
df = pd.read_csv('train_all_tasks.csv')

# Train the model
model.fit(
    x_train, 
    [y_train, y_train_task_b], 
    batch_size=32, 
    epochs=4, 
    validation_data=(x_val, [y_val, y_val_task_b])
)

# Save the model
model.save("task_b.keras")
```

### Making Predictions

```python
# Load the trained model
model = keras.models.load_model("task_b.keras")

# Prepare input text
text = ["Your text here"]
vectorized_text = vectorizer(np.array([[text[0]]]))

# Get predictions
binary_pred, category_pred = model.predict(vectorized_text)
```

## Training Results

After 4 epochs:

| Metric | Training | Validation |
|--------|----------|------------|
| Task A Accuracy | 95.96% | 81.21% |
| Task B Accuracy | 100% | 100% |
| Task A Loss | 0.1171 | 0.5440 |
| Task B Loss | 8.04e-05 | 1.01e-04 |

## File Structure

```
.
├── train_all_tasks.csv          # Training dataset
├── glove.6B.100d.txt            # GloVe embeddings
├── pre_trained_word_embeddings.ipynb  # Training notebook
└── task_b.keras                 # Saved model
```

## Key Features

- **Multi-task Learning**: Simultaneously learns binary and multi-class classification
- **Pre-trained Embeddings**: Leverages GloVe embeddings for better semantic understanding
- **Bidirectional LSTM**: Captures context from both directions in text sequences
- **Efficient Tokenization**: Handles up to 20,000 unique tokens

## Limitations

- Model shows signs of overfitting (training accuracy much higher than validation)
- Task B predictions may be biased towards the majority class
- Vocabulary coverage limited to GloVe embeddings (22.7% of words not found)

## Future Improvements

- Implement dropout layers to reduce overfitting
- Add class weights to handle imbalanced data
- Experiment with different architectures (CNN, Transformer)
- Use more recent embeddings (Word2Vec, FastText, BERT)
- Increase training data and apply data augmentation

## License

This project uses the EDOS dataset and GloVe embeddings. Please cite the original sources when using this code.

## References

- GloVe: Global Vectors for Word Representation
- EDOS: Explainable Detection of Online Sexism dataset
- Keras Documentation: https://keras.io/
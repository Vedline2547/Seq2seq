# Seq2Seq LSTM for English-to-French Translation

## Overview

This project implements a basic **Sequence-to-Sequence (Seq2Seq)** neural network using **PyTorch** and **LSTM (Long Short-Term Memory)** networks for a simple English-to-French translation task.

The model consists of an **Encoder** that processes English sentences and a **Decoder** that generates the corresponding French translations using teacher forcing during training.

Although the dataset is intentionally small for educational purposes, the project demonstrates the complete workflow for building a neural machine translation model.

---

## Features

- Builds custom vocabularies for source and target languages.
- Tokenizes sentences using special tokens:
  - `<PAD>`
  - `<SOS>`
  - `<EOS>`
  - `<UNK>`
- Converts text into numerical sequences.
- Implements a custom PyTorch `Dataset` and `DataLoader`.
- Uses an LSTM-based Encoder.
- Uses an LSTM-based Decoder.
- Combines both into a Seq2Seq architecture.
- Trains using Teacher Forcing.
- Performs inference to translate English sentences into French.

---

## Dataset

### English Sentences

- hello
- how are you
- goodmorning
- thank you
- goodnight

### French Sentences

- bonjour
- comment ca va
- bon matin
- merci
- bonne nuit

---

## Project Structure

```
Seq2Seq/
│
├── main.py          # Complete implementation
├── README.md
```

---

## Model Architecture

```
English Sentence
        │
        ▼
 Tokenization
        │
        ▼
 Embedding Layer
        │
        ▼
 Encoder LSTM
        │
 Hidden & Cell States
        │
        ▼
 Decoder LSTM
        │
        ▼
 Linear Layer
        │
        ▼
 French Translation
```

---

## Technologies Used

- Python
- PyTorch
- NumPy

---

## Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/seq2seq-lstm-translation.git
```

Navigate to the project directory:

```bash
cd seq2seq-lstm-translation
```

Install dependencies:

```bash
pip install torch numpy
```

---

## Running the Project

Execute:

```bash
python main.py
```

---

## Training

The model uses:

- LSTM Encoder
- LSTM Decoder
- Adam Optimizer
- CrossEntropyLoss
- Teacher Forcing

Example:

```python
train(model, dataloader, optimizer, criterion, device)
```

---

## Translation Example

```python
sentence = "goodmorning"

translation = translate_sentence(
    model,
    sentence,
    english_vocab,
    french_vocab,
    max_len_eng,
    max_len_fr,
    device
)

print(translation)
```

Possible output:

```
bon matin
```

---

## Hyperparameters

| Hyperparameter | Value |
|---------------|------:|
| Embedding Dimension | 64 |
| Hidden Dimension | 128 |
| Number of LSTM Layers | 2 |
| Batch Size | 2 |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | CrossEntropyLoss |
| Teacher Forcing Ratio | 0.5 |

---

## Learning Objectives

This project demonstrates how to:

- Build vocabularies from text.
- Tokenize natural language sentences.
- Create custom PyTorch datasets.
- Use DataLoader for batching.
- Build Encoder and Decoder LSTM networks.
- Implement a Seq2Seq architecture.
- Train using Teacher Forcing.
- Generate translations using greedy decoding.
- Perform inference with a trained model.

---

## Future Improvements

- Train on a much larger bilingual dataset.
- Add an Attention mechanism.
- Replace LSTMs with GRUs.
- Implement Transformer-based translation.
- Use Beam Search decoding.
- Apply pretrained word embeddings (e.g., GloVe or FastText).
- Improve translation quality through larger vocabularies and longer training.

---

## License

This project is intended for educational purposes and experimentation with Sequence-to-Sequence models in PyTorch.

---

## Author

Developed as a hands-on deep learning project for learning **Sequence-to-Sequence (Seq2Seq) Neural Machine Translation using LSTMs in PyTorch**.

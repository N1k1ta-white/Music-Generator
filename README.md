# Balkan Music AI Generator

Welcome to the Balkan Music AI Generator project! This repository contains the code, models, and tools for automatically generating traditional regional music (Bulgarian, Greek, Serbian, and Turkish) in MIDI format using cutting-edge deep learning techniques. 

## 📖 Project Overview
This project explores the automatic composition of regional folk and popular music. By training on a diverse dataset of MIDI files across several Balkan regions, the model learns the intricate melodic, harmonic, and rhythmic structures distinctive to this music style. The system uses a specialized MIDI tokenizer to convert standard MIDI files into a minimal sequence of discrete tokens, effectively treating music generation as a Natural Language Processing (NLP) task.

## 🧠 Model Architectures
This project supports multiple architectural approaches for sequence-based music generation, allowing for experimentation between purely attention-based and recurrence-based learning.

### 1. Custom Transformer Model (Primary)
The core of our music generation is powered by a custom **19.3M parameter Transformer** model, specifically tailored for sequence-based music generation. 
- **Type**: Transformer Decoder-Only (Autoregressive, similar to GPT).
- **Hyperparameters**: 6 Layers, 8 Attention Heads, 512 `d_model` dimension, 2048 `dim_feedforward` dimension, and 0.1 Dropout.
- **~19.3 Million Parameters**: A balanced parameter size that successfully captures complex musical dependencies (polyphony, tempo variations, styles) while remaining lightweight enough to be trained efficiently on consumer GPU hardware.
- **RoPE (Rotary Position Embedding)**: Unlike standard absolute positional embeddings, RoPE injects relative positional information at every layer. This allows the model to extrapolate better to longer sequence lengths, ensuring that the generated melodies maintain better long-term coherence, continuous rhythm, and timing structure (up to 2048+ tokens).

### 2. RNN with Attention (LSTM / GRU)
We also implemented a hybrid architecture, `RNNModel_Attention`, combining recurrent memory networks with attention mechanisms:
- **Type**: Recurrent Neural Network augmented with Global Self-Attention.
- **Flexibility**: Interchangable gating layers, dynamically configurable to use either **LSTM** or **GRU** recurrent cells.
- **Attention Mechanism**: To overcome standard RNN memory bottlenecks on long musical sequences, this architecture processes the padded sequence output of the RNN stack through a Multi-Head Self-Attention block (which also optionally supports RoPE).
- **Why we use it**: LSTMs scale chronologically and organically track sequential state progression—a strong inductive bias for local melodic structure. By adding an attention layer on top, the network gains the ability to "look back" at distant musical motifs (e.g., repeating a chorus from 30 seconds ago) while leaning on the parameter-efficient RNN backbone for immediate note-to-note transitions.

## ⚡ Tokenizer & Quantization Techniques
To make the model efficient, music is encoded using aggressively quantized tokens to minimize the vocabulary size. A smaller vocabulary speeds up the softmax computations and reduces the memory footprint of the embedding layer.

- **Time Shift Resolution**: Quantized to 10 ms steps, with a maximum of 20 bins (up to 200 ms per token step). Longer pauses are constructed utilizing multiple sequential time-shift tokens.
- **Velocity Bins**: Reduces standard 0-127 MIDI velocities down to just 8 distinct dynamic levels, generalizing volume profiles effectively.
- **416-Token Vocabulary**: The `MIDITokenizer` generates a highly efficient total vocabulary size of roughly **416 tokens** (optimized for genre-agnostic generation). The breakdown is:
  - **Special Tokens** (3): `PAD`, `BOS`, `EOS`.
  - *(Optional)* **Control / Style Tokens**: Conditioning tokens for regions (`bulgarian`, `greek`, `srbije`, `turkish`) exist in the tokenizer but are structurally **disabled** (`use_styles=False`) by default to train a robust **genre-agnostic** model mixed from all datasets.
  - **Programs / Instruments** (129): 128 Standard GM Instruments + 1 Drum track.
  - **Note Events** (256): 128 Note-On, 128 Note-Off.
  - **Time Shifts** (20): `TIME_SHIFT_BINS`.
  - **Velocities** (8): `VELOCITY_BINS`.

## 🎵 Inference & Generation Techniques
Generating music that is both structured and creative is a challenging task. We utilize state-of-the-art decoding strategies natively implemented in our `GenerationModule` class to intelligently sample the output tensor logits:

### 1. Temperature, Top-K, & Top-P (Nucleus) Sampling
- **How it works**: `Temperature` scales logits before applying softmax to flatten or sharpen probabilities. `Top-K` trims the distribution to the $K$ most likely next tokens. `Top-P` restricts choices to a dynamic subset of tokens making up $P$% cumulative probability.
- **Why we use it**: It prevents the model from picking highly improbable "glitch" notes, ensuring the music stays melodically coherent while preserving rhythmic creativity and avoiding repetitive loops.

### 2. Beam Search
- **How it works**: Keeps track of multiple potential sequences (`beam_width`) simultaneously at each inference step, selecting the branch with the highest overall sequence probability, normalized by length penalties.
- **Why we use it**: Highly effective for harmonization and polyphonic sections where local greediness (greedily picking the best single note now) might lead to a dead-end harmonically later on.
- **N-Gram Blocking**: The inference engine supports `no_repeat_ngram_size` to block infinite loops of repeating the same musical arpeggios or drum lines.

## 📁 Repository Structure

- `ai/model.py`: Source code for the Custom `TransformerModelWithRoPE` definition, Attention Mechanisms, and the `GenerationModule` inference utilities.
- `ai/train.ipynb`: Main notebook handling Tokenization, Quantization validation, Dataset batch tracking, PyTorch training loops, and Model instantiation.
- `midi_files/`: Raw downloaded `.mid` datasets categorized by regional style (`bulgarian/`, `greek/`, `srbije/`, `turkish/`).
- `links/`: Text lists archiving the URLs from which the raw MIDI datasets were scraped.
- `processed_data/`: Caches processed structures including metadata, parsed sequences, and the `processed_data.npz` array matrix (used directly to load model batches without re-parsing MIDI).
- `music/` & `music2/`: Output directories holding generated MIDI outputs using various generation parameters, unconditional runs, and best curated pieces.

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- PyTorch (With CUDA/MPS acceleration highly recommended)
- `mido`, `numpy`, `matplotlib`, and `mamba-ssm` (if experimenting with the Mamba architecture).

### Usage Workflow

1. **Dataset Preparation**: 
   Open `download_dataset.ipynb` to download and scrape the initial MIDI files from the sources documented in the `links/` directory.
2. **Pre-Processing and Training**: 
   Open `ai/train.ipynb`. Run the top cells to invoke the `MIDITokenizer` over the downloaded `midi_files/`. This will populate `processed_data/`. Continue running the cells to initialize the 19.3M parameter model and execute the training loop. Progress logs automatically to `ai/training_log.csv`.
3. **Generation**: 
   Under the inference section of `ai/train.ipynb`, utilize `model.generate()` or `model.beam_search()` passing the start token (`[tokenizer.BOS]`) to compose new pieces from scratch. Adjust Top-K, Top-P, and Beam Search parameters directly in the call to tailor the creativity and structure of the result!

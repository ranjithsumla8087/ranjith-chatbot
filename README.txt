GPT-2 Custom Chatbot

Overview

This project fine-tunes the GPT-2 language model using a custom ShareGPT-style conversation dataset. The chatbot can generate responses based on patterns learned from the training data.

Features

- Fine-tuned GPT-2 model
- Custom conversation dataset support
- Interactive chatbot interface
- Built using Hugging Face Transformers
- Training and inference scripts included

Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- Datasets Library
- Accelerate

Project Structure

project/
│
├── train_chatbot.py
├── chat.py
├── final_chatbot_model/
│   ├── config.json
│   ├── generation_config.json
│   ├── model.safetensors
│   ├── tokenizer.json
│   └── tokenizer_config.json
└── README.md

Installation

1. Clone the repository

git clone <repository-url>
cd <repository-name>

2. Create virtual environment

python -m venv myenv
myenv\Scripts\activate

3. Install dependencies

pip install torch transformers datasets accelerate

Training

Run:

python train_chatbot.py

The model will be trained on the provided dataset and saved to:

final_chatbot_model/

Running the Chatbot

python chat.py

Example:

You: Hello
Bot: Hello! How can I help you today?

Model Information

- Base Model: GPT-2
- Training Epochs: 1
- Framework: Hugging Face Transformers
- Fine-Tuning Method: Causal Language Modeling

Author

Ranjith Kumar

Future Improvements

- Train on larger datasets
- Improve response quality
- Build a web interface using Flask or Streamlit
- Deploy on Hugging Face Spaces
- Add conversation memory
Dataset Information

The chatbot was fine-tuned using a ShareGPT-style conversation dataset stored in JSONL format.

Dataset Format

Each record contains a conversation with multiple messages:

{
  "conversations": [
    {
      "from": "human",
      "value": "Hello"
    },
    {
      "from": "gpt",
      "value": "Hi! How can I help you?"
    }
  ]
}

Dataset Characteristics

- Format: JSONL (JSON Lines)
- Conversation Style: Human-AI dialogues
- Training Type: Causal Language Modeling
- Tokenizer: GPT-2 Tokenizer
- Maximum Sequence Length: 128 tokens
- Data Processing: Conversations are merged into a single text sequence before tokenization

Usage

The dataset is loaded using the Hugging Face Datasets library and used to fine-tune GPT-2 for conversational response generation.

Note: The dataset is not included in this repository due to size and licensing considerations.
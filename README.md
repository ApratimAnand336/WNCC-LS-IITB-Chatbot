# IITB Academic RAG Chatbot

This project is a Retrieval-Augmented Generation (RAG) chatbot built using official IIT Bombay academic documents. It can answer questions related to academic rules, grading, registration, and other institute regulations.

## Before Running

You will need two API keys.

### 1. Google AI Studio API Key

Create a free API key from:

https://aistudio.google.com/api-keys

Copy the key and replace the value of `API_KEY` in the code.

### 2. Hugging Face Access Token

Create a Hugging Face access token from:

https://huggingface.co/settings/tokens

Copy the token and replace the value of `HF_TOKEN` in the code.

## Running the Chatbot

### Streamlit UI (Recommended)

To launch the chatbot with the Streamlit interface, run:

```bash
streamlit run RAG.py
```

This opens a simple chat interface in your browser.

### Terminal Version

A terminal-based chatbot is also included. Before running it, uncomment the following line in the code:

```python
main(doc)
```

Then execute:

```bash
python RAG.py
```

This version runs entirely in the terminal and is slightly faster since it does not launch the Streamlit interface.

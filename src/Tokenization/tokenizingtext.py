import os
import re
import urllib.request
import torch
import tiktoken # already has BPE 

tokenizer = tiktoken.encoding_for_model("gpt2") # we can use this tokenizer to tokenize the text and get the token ids for each word in the text. 

url = ("https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/refs/heads/main/ch02/01_main-chapter-code/the-verdict.txt") 
from pathlib import Path
file_path = Path(__file__).resolve().parent.parent / "data" / "the-verdict.txt"

if not file_path.exists():
    file_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, file_path)

with open(file_path, "r", encoding="utf-8") as f:
    text = f.read()


result = re.split(r'([,:;.?_!"()\']|--|\s)', text)
result = [token for token in result if token.strip() != '']
total_words = sorted(set(result))
vocab_size = len(total_words)
vocab = {word: integer for integer, word in enumerate(total_words)} #we have this vocab now we assign token ids to each word in voca


token_ids = tokenizer.encode(text)
print(len(token_ids))



"""
class SimpleTokenizer:
    def __init__(self, vocab):
        self.vocab = vocab
        self.reverse_vocab = {i: word for word, i in vocab.items()}

    def encode(self, text):
        tokens = re.split(r'([,:;.?_!"()\']|--|\s)', text)
        tokens = [token for token in tokens if token.strip() != '']
        token_ids = [self.vocab[token] for token in tokens if token in self.vocab]
        return token_ids

    def decode(self, token_ids):
        tokens = [self.reverse_vocab[token_id] for token_id in token_ids if token_id in self.reverse_vocab]
        return ''.join(tokens)

tokenizer = SimpleTokenizer(vocab);
""" 
import urllib.request
from pathlib import Path
import torch

url = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
p = Path(__file__).with_name('input.txt')

if not p.is_file():
    urllib.request.urlretrieve(url, p)

text = p.read_text(encoding='utf-8')


# print("length of dataset in characters: ", len(text))

# let's look at the first 1000 characters
# print(text[:1000])

# here are all the unique characters that occur in this text
chars = sorted(list(set(text)))
vocab_size = len(chars)
# print(''.join(chars))
# print(vocab_size)

# create a mapping from char to int and int to char
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s] # encoder: take a string, output a list of integers
decode = lambda l: ''.join([itos[i] for i in l]) # decoder: take a list of integers, output a string

# print(encode("hiii there"))
# print(decode(encode("hiii there")))

data = torch.tensor(encode(text), dtype=torch.long)
# print(data.shape, data.dtype)
print(data[:1000])

split_boundary = int(0.9 * len(text))
train_data = data[:split_boundary]
val_data = data[split_boundary:]

block_size = 8 # chunk of data fed into the transformer at once
train_data[:block_size + 1]
from typing import Any
import urllib.request
from pathlib import Path
import torch
import torch.nn as nn
from torch.nn import functional as F

# hparams

block_size = 256 # chunk of data fed into the transformer at once, context of 256 previous characters. used to predict the 257th char
batch_size = 64 # how many independent sequences will we process in parallel?
learning_rate = 3e-4
device = 'cuda' if torch.cuda.is_available() else 'cpu'

max_iters = 5000 # total number of training steps (one batch + one optimizer update each)
eval_interval = 500 # every 500 steps, pause training and measure train/val loss
eval_iters = 200 # when measuring, average the loss over 200 batches for a stable estimate
n_embd = 384 # how many numbers describe a token in a model (also d_model)
# head_size = 16 # length of q,k,v vectors in one attention head
n_head = 6
n_layer = 6
dropout = 0.2




torch.manual_seed(1337)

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

data = torch.tensor(encode(text), dtype=torch.long) # encoding the entire text from input.txt
# print(data.shape, data.dtype)
# print(data[:1000])

split_boundary = int(0.9 * len(text))
train_data = data[:split_boundary]
val_data = data[split_boundary:]



x = train_data[:block_size] # inputs to the transformer
y = train_data[1:block_size+1] # the next block_size characters because y contains the labels for each of the chars in x
for t in range(block_size):
    context = x[:t+1] # context is all the characters up to the current point
    target = y[t] # target/label is always the next char
#     print(f"when input is {context} the target: {target}")
# print(f"compare that with {train_data[:block_size+1]}")

def get_batch(split: str) -> tuple[torch.Tensor, torch.Tensor]:
    data = train_data if split == 'train' else val_data
    # cut out chunks (blocks) of length = block_size starting at random positions. 
    # each chunk becomes one row of the batch which is why this is also batch_size long
    ix = torch.randint(len(data) - block_size, (batch_size, ))
    # x is the context. get chunks (blocks) at each i and torch.stack (concatenate) them together
    x = torch.stack([data[i:i+block_size] for i in ix])
    # y holds the character that comes next
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x,y

xb, yb = get_batch('train')

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

# print('inputs:')
# print(xb.shape) # (batch_size, block_size) = (4,8)
# print(xb)
# print('targets:')
# print(yb.shape) # (batch_size, block_size) = (4,8)
# print(yb)

# (batch_size, block_size): one row per block, and there's batch_size many rows
# all together they form one batch

# compares query with keys that tells us how tokens relate
# one head does this for every token at the same time. 
class Head(nn.Module):
    """ one head of self-attention"""

    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

        self.dropout = nn.Dropout(dropout)


    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)

        # compute attention scores
        wei = q @ k.transpose(-2, -1) * C**-0.5 # (B, T, C) @ (B, C, T) -> (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf')) # (B, T, T)
        wei = F.softmax(wei, dim=-1) # (B, T, T)

        wei = self.dropout(wei)

        # perform the weighted aggregation of the values
        v = self.value(x) # (B, T, C)
        out = wei @ v # (B, T, T) @ (B, T, C) -> (B, T, C)
        return out

# multi-head means several separate heads running in parallel, each iwth its own k,q,v layers
# why? -> one head produces one set of attention weights per token. That means it can only follow
# one kind of relationship at a time. With 4 heads, each can learn to look for something different:
# one for the previous character, one for hte start of the current word, one for vowels and so on. 
class MultiHeadAttention(nn.Module):
    """ multiple heads of self-attention in parallel"""

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(num_heads * head_size, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out


class FeedForward(nn.Module):
    """ a simple linear layer followed by a non-linearity"""

    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


# corresponds to figure 1 in "attention is all you need", but without cross-attention
# i.e. only the right side
class Block(nn.Module):
    """ Transformer block: communication (attention) followed by computation (FeedForward)"""
    def __init__(self, n_embd, n_head):

        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = self.sa(self.ln1(x))
        x = self.ffwd(self.ln2(x))
        return x

class BigramLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        # each token directly reads off the logits for the next token from a lookup table
        # it's just a lookup table. nn.Embedding(65, 65) creates a 65x65 matrix
        # so row 24, say "h", holds 65 numbers each describing how likely it is for that character to come after "h"
        # the raw scores are called logits, softmax turns them into probabilities later
        # ignore everything above, n_embd was introduced so row 24 no longer means "scores for what follow h"
        # It's not just a learned description of "h" as 32 (n_embd) numbers. Training decides what those numbers encode
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        # the average of "dog, bites, man" is the same as the average of "man, bites, dog". 
        # Fix: give each position its own learned vector too. the table below has
        # block_size (8) rows, one for position 0, one for position 1, etc. 
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd)
        # the model needs a way to get from 32 (n_embd) numbers back to 65 scores. 
        # nn.Linear does x @ W + b with W mapping 32 -> 65. 
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        # idx and targets are both (Batch,Time) tensor of integers
        tok_emb = self.token_embedding_table(idx) # (Batch,Time,Channel)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device)) # (T, C)
        x = tok_emb + pos_emb # (B, T, C)
        x = self.blocks(x) # (B, T, C)
        x = self.ln_f(x) # (B,T,C)
        logits = self.lm_head(x) # (B, T, vocab_size)

        if targets is None:
            loss = None
        else:
            # have to reshape logits and targets into what pytorch expects for cross_entropy
            B, T, C = logits.shape
            # pytorch expects (minibatch,C)
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)

            loss = F.cross_entropy(logits, targets)

        return logits, loss

    # generate new text, one character at a time
    # to get 100 characters, you predict one, append it and predict again with the 
    # longer sequence, 100 times for loop does exactly that
    def generate(self, idx, max_new_tokens):
        # idx is (B,T) array of indices in the current context (text so far)
        # T is time, T = 0 is the initial starting context. during the loop T->T+1->T+2
        for _ in range(max_new_tokens):

            idx_cond = idx[:, -block_size:]

            # get the predictions
            # meaning: one row of 65 scores for every position in idx
            # logits shape: (1, 1, 65)
            logits, loss = self(idx_cond) # same as doing m(idx) from outside the class. it runs forward()
            # focus only on the last time step
            logits = logits[:, -1, :] # becomes (B,C)
            # apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1) # (B,C)
            # sample from the distribution created by the softmax
            # sample meaning: select 1 sample from probs based on their individual probabilities
            idx_next = torch.multinomial(probs, num_samples=1) # (B,1)
            # idx is now the prompt plus all the generated tokens
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)

        return idx



model = BigramLanguageModel()
m = model.to(device)
logits, loss = m(xb, yb)
# print(logits.shape) # prints (4,8,65). for each of the 32 positions in the batch, you get a guess 
# at each character (the 65 scores)
# print(loss)
idx = torch.zeros((1,1), dtype=torch.long)
# print(decode(m.generate(idx, max_new_tokens=100)[0].tolist()))

optimizer = torch.optim.AdamW(m.parameters(), lr=learning_rate)

for iter in range(max_iters):

    if (iter % eval_interval == 0 or iter == max_iters - 1):
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
        print(f"loss at iter={iter}: {loss.item()}")
    xb, yb = get_batch('train')

    logits, loss = m(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()




print(loss.item())

context = torch.zeros((1,1), dtype=torch.long, device=device)
print(decode(m.generate(context, max_new_tokens=100)[0].tolist()))

B,T,C = 4,8,2
sdfsdf = 1
asdfasdf = 1
#!/usr/bin/env python3
"""The GPT-2 examples of Lecture 27: real tokens, real next-token
probabilities, and a real attention pattern, for one sentence. Writes
results/gpt2.json, which make_figures.py reads. Needs PyTorch and the
transformers package, and downloads the smallest GPT-2 (124 million
weights) on first use."""
import json
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

SENTENCE = "The comet that the astronomers had lost for a year was found again exactly where Gauss said"
SUBJECTS = [" comet", " comets", " woman"]
SPLIT_EXAMPLES = [" comet", " Gauss", " trapezoidal", " eigenvalue"]

tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager").eval()

def pieces(text):
    return [tokenizer.decode(i) for i in tokenizer(text)["input_ids"]]

def next_tokens(text, n):
    with torch.no_grad():
        p = torch.softmax(model(**tokenizer(text, return_tensors="pt")).logits[0, -1], dim=-1)
    top = torch.topk(p, n)
    return [(tokenizer.decode(i), float(v)) for v, i in zip(top.values, top.indices)]

tokens = pieces(SENTENCE)
print(f"[tokens] {len(tokens)} tokens: {tokens}")
splits = {word.strip(): pieces(word) for word in SPLIT_EXAMPLES}
for word, parts in splits.items():
    print(f"[tokens] {word!r} -> {parts}")
prediction = next_tokens(SENTENCE, 6)
print("[next] " + ", ".join(f"{t!r} {p:.3f}" for t, p in prediction))
by_subject = {}
for subject in SUBJECTS:
    by_subject[subject.strip()] = next_tokens(SENTENCE.replace(" comet", subject), 3)
    print(f"[subject] {subject!r}: " + ", ".join(f"{t!r} {p:.2f}" for t, p in by_subject[subject.strip()]))

# The attention of every head when " it" has been appended. The head shown in
# the lecture is the one in which " it" puts the most weight on " comet".
continued = pieces(SENTENCE + " it")
with torch.no_grad():
    attention = torch.stack(model(**tokenizer(SENTENCE + " it", return_tensors="pt"),
                                  output_attentions=True).attentions)[:, 0]      # block, head, from, to
last, comet = len(continued) - 1, continued.index(" comet")
on_comet = attention[:, :, last, comet]
block, head = divmod(int(on_comet.argmax()), attention.shape[1])
row = attention[block, head, last]
print(f"[attention] block {block + 1} of {attention.shape[0]}, head {head + 1} of {attention.shape[1]}: "
      + ", ".join(f"{continued[j]!r} {row[j]:.2f}" for j in torch.argsort(row, descending=True)[:6]))
n_larger = int((on_comet > 0.1).sum())
print(f"[attention] heads that put more than 0.1 of the weight of ' it' on ' comet': {n_larger} of {on_comet.numel()}")

json.dump({"sentence": SENTENCE, "tokens": tokens, "splits": splits, "prediction": prediction,
           "by_subject": by_subject, "continued": continued, "block": block + 1, "head": head + 1,
           "attention": attention[block, head].tolist(), "n_heads_on_comet": n_larger,
           "n_heads": int(on_comet.numel()), "n_weights": sum(p.numel() for p in model.parameters()),
           "n_blocks": model.config.n_layer, "width": model.config.n_embd,
           "vocabulary": tokenizer.vocab_size, "context": model.config.n_positions},
          open("results/gpt2.json", "w"), indent=1)

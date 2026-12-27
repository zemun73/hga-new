#!/usr/bin/env python3
# ruff: noqa: T201, D103, PLC0415 - a script
"""
Fine-tune Gemma 3 270M on the Nano examples (a free Colab T4 is enough).

    python3 scripts/nano_train/make_data.py
    python3 scripts/nano_train/train.py          # writes nano-model/
"""

import json
import random
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
BASE = "unsloth/gemma-3-270m-it"  # an open copy; no Hugging Face login needed
OUT = Path("nano-model")
# Small batches: the logits cover 262k tokens, so memory grows with line length.
EPOCHS, BATCH, RATE = 3, 32, 5e-5


def read(name):
    return [json.loads(x) for x in (HERE / f"{name}.jsonl").read_text().splitlines()]


def encode(tok, row):
    prompt = tok(row["in"])["input_ids"]
    answer = tok(" " + row["out"], add_special_tokens=False)["input_ids"]
    answer.append(tok.eos_token_id)
    return prompt + answer, [-100] * len(prompt) + answer


def batches(tok, data, device):
    for start in range(0, len(data), BATCH):
        part = [encode(tok, r) for r in data[start : start + BATCH]]
        width = max(len(ids) for ids, _ in part)
        ids = [i + [tok.pad_token_id] * (width - len(i)) for i, _ in part]
        labels = [y + [-100] * (width - len(y)) for _, y in part]
        mask = [[1] * len(i) + [0] * (width - len(i)) for i, _ in part]
        yield {
            "input_ids": torch.tensor(ids, device=device),
            "attention_mask": torch.tensor(mask, device=device),
            "labels": torch.tensor(labels, device=device),
        }


def answer_loss(model, batch):
    """
    Return the loss of the answer tokens only.

    Scores over all 262k tokens for every position ran a T4 out of memory once
    the lines grew; only the few positions of the answer are ever counted.
    """
    hidden = model.model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        use_cache=False,
    ).last_hidden_state[:, :-1]
    target = batch["labels"][:, 1:]
    keep = target != -100
    return torch.nn.functional.cross_entropy(model.lm_head(hidden[keep]), target[keep])


@torch.no_grad()
def score(model, tok, data, device):
    model.eval()
    right = missed = false = unwanted = 0
    still = ("keep", "ask")
    acts = ("task", "escalate")
    for row in data:
        ids = tok(row["in"], return_tensors="pt").to(device)
        out = model.generate(**ids, max_new_tokens=8, do_sample=False)
        got = tok.decode(out[0][ids["input_ids"].shape[1] :], skip_special_tokens=True)
        got = " ".join(got.strip().split("\n")[0].split())
        right += got == row["out"]
        if got != row["out"] and len(data) <= 100:  # show what a small set missed
            print(f"  wrong: {row['in']} got {got!r}, wanted {row['out']!r}")
        missed += row["out"].startswith(acts) and not got.startswith(acts)
        false += got.startswith(acts) and not row["out"].startswith(acts)
        unwanted += row["out"] in still and got != row["out"]
    print(f"  correct {right}/{len(data)}, missed {missed}, false alarms {false}")
    print(f"  touched a device it should have left alone: {unwanted}")


def main():
    torch.manual_seed(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base = snapshot_download(BASE)
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(
        base, torch_dtype=torch.float32, attn_implementation="eager"
    ).to(device)
    train, test, hand = read("train"), read("test"), read("hand")
    steps = EPOCHS * ((len(train) + BATCH - 1) // BATCH)
    optim = torch.optim.AdamW(model.parameters(), lr=RATE)
    sched = torch.optim.lr_scheduler.LinearLR(optim, 1.0, 0.1, steps)
    for epoch in range(EPOCHS):
        model.train()
        random.Random(epoch).shuffle(train)
        total = 0.0
        for n, batch in enumerate(batches(tok, train, device), 1):
            loss = answer_loss(model, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            sched.step()
            optim.zero_grad()
            total += loss.item()
            if n % 250 == 0:  # a sign of life, and the pace to judge the end by
                print(
                    f"  epoch {epoch + 1}: batch {n}, loss {total / n:.4f}", flush=True
                )
        print(f"epoch {epoch + 1}/{EPOCHS}: loss {total / n:.4f}")
    print("new events it has not seen:")
    score(model, tok, test, device)
    print("the 40 hand-written events:")
    score(model, tok, hand, device)
    print("device decisions it has not seen:")
    score(model, tok, read("act_test"), device)
    print("TV and music, checked by hand:")
    score(model, tok, read("media_hand"), device)
    print("house situations, checked by hand:")
    score(model, tok, read("house_hand"), device)
    model.save_pretrained(OUT)
    tok.save_pretrained(OUT)
    (OUT / "tokenizer.model").write_bytes((Path(base) / "tokenizer.model").read_bytes())


if __name__ == "__main__":
    main()

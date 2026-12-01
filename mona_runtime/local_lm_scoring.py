"""CPU causal-LM likelihoods with explicit BOS/EOS and padding exclusion."""

from typing import Any

import torch


def sequence_log_likelihood(logits: torch.Tensor, ids: torch.Tensor,
                            mask: torch.Tensor) -> torch.Tensor:
    if logits.shape[:2] != ids.shape or ids.shape != mask.shape or ids.shape[1] < 2:
        raise ValueError("Incompatible language-model tensors")
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite language-model logits")
    values = logits[:, :-1].float().log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
    return (values * mask[:, 1:]).sum(-1)


def score_sentences(model: Any, tokenizer: Any, texts: list[str], batch_size: int = 8,
                    max_tokens: int = 256) -> list[float]:
    """Score hypotheses only, without reference text, prompts, or generation."""
    if not texts or batch_size < 1 or max_tokens < 2:
        raise ValueError("Invalid scoring request")
    if next(model.parameters()).device.type != "cpu" or model.training:
        raise ValueError("Expected frozen CPU evaluation model")
    sequences = [[tokenizer.bos_token_id, *tokenizer.encode(text, add_special_tokens=False),
                  tokenizer.eos_token_id] for text in texts]
    if any(len(seq) > max_tokens for seq in sequences):
        raise ValueError("Hypothesis exceeds the declared limit; never truncate silently")
    result = [0.0] * len(texts)
    ordered = sorted(range(len(texts)), key=lambda i: len(sequences[i]))
    for start in range(0, len(ordered), batch_size):
        indices = ordered[start:start + batch_size]
        length = max(len(sequences[i]) for i in indices)
        ids = torch.full((len(indices), length), tokenizer.eos_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for row, index in enumerate(indices):
            ids[row, :len(sequences[index])] = torch.tensor(sequences[index])
            mask[row, :len(sequences[index])] = 1
        with torch.inference_mode():
            logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
            scores = sequence_log_likelihood(logits, ids, mask).tolist()
        for index, score in zip(indices, scores):
            result[index] = score
    return result

"""Shared ESM-2 loading and zero-shot scoring.

Track A (zero-shot, frozen embeddings) and Track B (LoRA) both load ESM-2
through `load_esm` so the two tracks cannot quietly end up using different
checkpoints, devices or precision.

Model sizes (start small, scale up once the pipeline runs end to end):

    35M   facebook/esm2_t12_35M_UR50D     pipeline development
    150M  facebook/esm2_t30_150M_UR50D    main model
    650M  facebook/esm2_t33_650M_UR50D    needs 4-bit, T4-tight
"""

from __future__ import annotations

import torch

# ESM-2 context limit in residues, excluding <cls> and <eos>.
MAX_RESIDUES = 1022

MODELS = {
    "35M": "facebook/esm2_t12_35M_UR50D",
    "150M": "facebook/esm2_t30_150M_UR50D",
    "650M": "facebook/esm2_t33_650M_UR50D",
}

DEFAULT_MODEL = "35M"


def resolve_model(name: str) -> str:
    """Accept either a short name ("150M") or a full HuggingFace id."""
    return MODELS.get(name, name)


def pick_device(device: str | None = None) -> str:
    if device is not None:
        return device
    if torch.cuda.is_available():
        return "cuda"
    # mps works for the 35M model on a Mac, which is handy for testing the
    # pipeline without burning Colab GPU hours.
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_esm(
    model_name: str = DEFAULT_MODEL,
    head: str = "mlm",
    device: str | None = None,
    quantize_4bit: bool = False,
    eval_mode: bool = True,
):
    """Load an ESM-2 checkpoint and its tokenizer.

    Parameters
    ----------
    model_name:
        Short name from `MODELS` ("35M", "150M", "650M") or a full
        HuggingFace model id.
    head:
        ``"mlm"`` for `EsmForMaskedLM`, used by zero-shot masked-marginal
        scoring. ``"encoder"`` for the bare `EsmModel`, used for frozen
        embeddings and as the LoRA backbone under a regression head.
    device:
        ``"cuda"``, ``"mps"``, ``"cpu"``, or None to choose automatically.
        Ignored when `quantize_4bit` is set, since bitsandbytes places the
        weights itself.
    quantize_4bit:
        Load the backbone in 4-bit (QLoRA). Requires a CUDA GPU and
        bitsandbytes; it is the most likely thing to break on free-tier
        hardware, so test this path early rather than the week of the deadline.
    eval_mode:
        Put the model in eval mode. Set False when fine-tuning.

    Returns
    -------
    ``(tokenizer, model, device)``
    """
    from transformers import AutoTokenizer, EsmForMaskedLM, EsmModel

    repo = resolve_model(model_name)
    cls = {"mlm": EsmForMaskedLM, "encoder": EsmModel}.get(head)
    if cls is None:
        raise ValueError(f"head must be 'mlm' or 'encoder', got {head!r}")

    tokenizer = AutoTokenizer.from_pretrained(repo)

    if quantize_4bit:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "quantize_4bit=True needs a CUDA GPU; bitsandbytes does not "
                "support CPU or Apple MPS. Use the unquantised path locally."
            )
        from transformers import BitsAndBytesConfig

        config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = cls.from_pretrained(repo, quantization_config=config, device_map="auto")
        resolved = str(next(model.parameters()).device)
    else:
        resolved = pick_device(device)
        model = cls.from_pretrained(repo, **_extra_kwargs(head)).to(resolved)

    if eval_mode:
        model.eval()
    return tokenizer, model, resolved


def _extra_kwargs(head: str) -> dict:
    """EsmModel otherwise adds a randomly initialised pooler and warns about it.

    We only ever read `last_hidden_state`, so the pooler is dead weight, and
    the warning reads as though something is wrong with the checkpoint.
    """
    return {"add_pooling_layer": False} if head == "encoder" else {}


def wild_type_from_assay(df) -> str:
    """Recover the wild-type sequence from a ProteinGym assay table.

    Reverts the first single mutant in `mutated_sequence`, then verifies the
    result against every other row. The assertion is the point: if the
    recovered sequence disagrees with any mutant, the numbering is off and
    every downstream score would be wrong.
    """
    from .mutations import parse_mutant

    singles = df[~df["mutant"].str.contains(":")]
    wt_aa, pos, mt_aa = parse_mutant(singles["mutant"].iloc[0])
    seq = list(singles["mutated_sequence"].iloc[0])
    if seq[pos - 1] != mt_aa:
        raise AssertionError("mutant notation does not match mutated_sequence")
    seq[pos - 1] = wt_aa
    wt = "".join(seq)

    bad = [
        m
        for m in singles["mutant"]
        if wt[parse_mutant(m)[1] - 1] != parse_mutant(m)[0]
    ]
    if bad:
        raise AssertionError(
            f"{len(bad)} mutant(s) disagree with the recovered wild-type "
            f"sequence, e.g. {bad[0]}"
        )
    return wt


def _window_start(pos0: int, length: int) -> int:
    """Start of a MAX_RESIDUES window containing 0-based position `pos0`.

    All three of our proteins fit in the context window, so this never triggers
    for them. It is kept so the code does not silently truncate if someone adds
    a longer protein later.
    """
    if length <= MAX_RESIDUES:
        return 0
    return max(0, min(pos0 - MAX_RESIDUES // 2, length - MAX_RESIDUES))


@torch.no_grad()
def masked_log_probs(
    wt: str,
    positions,
    tokenizer,
    model,
    device: str,
    batch_size: int = 16,
) -> dict[int, torch.Tensor]:
    """Log-probabilities over the vocabulary at each masked position.

    Returns ``{1-based position: log-prob vector}``.
    """
    length = len(wt)
    out: dict[int, torch.Tensor] = {}
    positions = sorted(set(int(p) for p in positions))

    for i in range(0, len(positions), batch_size):
        batch = positions[i : i + batch_size]
        seqs, local_idx = [], []
        for p in batch:
            start = _window_start(p - 1, length)
            window = list(wt[start : start + MAX_RESIDUES])
            local = (p - 1) - start
            window[local] = tokenizer.mask_token
            # Space-separated so the mask token is tokenised as one token.
            seqs.append(" ".join(window))
            local_idx.append(local + 1)  # +1 for <cls>

        enc = tokenizer(seqs, return_tensors="pt", padding=True).to(device)
        logits = model(**enc).logits
        log_probs = torch.log_softmax(logits.float(), dim=-1)
        for k, (p, j) in enumerate(zip(batch, local_idx)):
            out[p] = log_probs[k, j].cpu()
    return out


def zero_shot_scores(
    wt: str,
    mutants,
    tokenizer,
    model,
    device: str,
    batch_size: int = 16,
) -> list[float]:
    """Masked-marginal zero-shot scores (Meier et al., 2021).

    score = log P(mutant aa) − log P(wild-type aa), with the position masked.
    More negative means more damaging, which is the opposite sign convention
    from the project's 0–1 "higher = more damaging" score, so do not mix them
    up when filling in the `score_mutation` contract.
    """
    from .mutations import parse_mutant

    parsed = [parse_mutant(m) for m in mutants]
    log_probs = masked_log_probs(
        wt, [p for _, p, _ in parsed], tokenizer, model, device, batch_size
    )
    aa_id = tokenizer.convert_tokens_to_ids
    return [
        float(log_probs[pos][aa_id(mt)] - log_probs[pos][aa_id(wt_aa)])
        for wt_aa, pos, mt in parsed
    ]

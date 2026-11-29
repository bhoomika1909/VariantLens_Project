"""Shared code for VariantLens.

Tracks A (data + baselines) and B (LoRA) both import from here so the two do not
drift apart. Track C imports `score_mutation` from `variantlens.contract`.

In Colab:

    !git clone https://github.com/bhoomika1909/VariantLens_Project.git
    import sys; sys.path.insert(0, "VariantLens_Project")
    from variantlens import splits, esm
"""

__version__ = "0.1.0"

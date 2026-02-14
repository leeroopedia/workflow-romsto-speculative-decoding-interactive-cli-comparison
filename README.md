# Speculative Decoding Interactive CLI Comparison

> Interactively compare speculative decoding, n-gram assisted speculative decoding (NASD), and standard autoregressive generation side-by-side in a terminal REPL.

## Overview

### What is this?

This tool lets you type a prompt and instantly see how three different text generation strategies produce output from the same language model. It measures throughput (tokens per second) and acceptance rates so you can directly compare the speed benefits of speculative decoding techniques against conventional generation.

### Why use this?

Standard autoregressive generation runs one forward pass per token, which underutilizes modern GPU hardware. Speculative decoding uses a smaller "drafter" model to propose multiple tokens at once, then verifies them in a single target model forward pass — often generating 2-4x faster. N-gram assisted speculative decoding (NASD) replaces the drafter model entirely with a lightweight n-gram lookup table, requiring no additional GPU memory. Without a comparison tool, evaluating these tradeoffs requires writing custom benchmarking scripts for each strategy.

### When to use this?

Use this workflow when you want to:

- **Benchmark** the throughput gains of speculative decoding vs. autoregressive baseline for a specific model pair
- **Tune hyperparameters** like gamma (draft count), sampling strategy, or n-gram order and observe the effect on acceptance rate and speed
- **Evaluate model pairs** to determine whether a given drafter/target combination provides meaningful speedups
- **Demonstrate** speculative decoding concepts with live, interactive examples

**Example use cases:**
- Comparing Llama-3.2-1B (drafter) + Llama-3.2-3B (target) throughput vs. Llama-3.2-3B alone
- Finding the optimal gamma value for your specific drafter/target pair
- Testing whether n-gram assisted decoding provides competitive speedups without a drafter model
- Visualizing which draft tokens get accepted vs. rejected using debug mode

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU with sufficient VRAM for both target and drafter models (8GB+ recommended for default Llama-3.2 models with int8 quantization)
- HuggingFace account with access to gated models (e.g., Llama-3.2)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-romsto-speculative-decoding-interactive-cli-comparison.git
cd workflow-romsto-speculative-decoding-interactive-cli-comparison
pip install -r requirements.txt
```

### Basic Usage

```bash
# Launch with default models (Llama-3.2-3B target, Llama-3.2-1B drafter)
python scripts/run_cli.py --device cuda

# Use CPU (much slower, for testing only)
python scripts/run_cli.py --device cpu

# Custom models without quantization
python scripts/run_cli.py \
    --target meta-llama/Llama-3.2-3B-Instruct \
    --drafter meta-llama/Llama-3.2-1B-Instruct \
    --no-quantize-target --no-quantize-drafter
```

Once running, type any prompt to see comparison output:
```
> What is the capital of France?
========== Speculative ==========
Out: The capital of France is Paris...
Acceptance rate: 0.750
Throughput: 45.2 tokens/s
========== Speculative ==========
========== Ngram Assisted ==========
Out: The capital of France is Paris...
Acceptance rate: 0.600
Throughput: 38.1 tokens/s
========== Ngram Assisted ==========
=========== Target AR ===========
Out: The capital of France is Paris...
Throughput: 22.8 tokens/s
=========== Target AR ===========
Throughput increase: 198.2%
```

---

## Project Structure

```
workflow-romsto-speculative-decoding-interactive-cli-comparison/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default hyperparameters and model settings
├── scripts/
│   └── run_cli.py                # Main entry point — launches the CLI
└── src/
    ├── __init__.py
    ├── cli.py                    # REPL loop, model loading, command handling
    ├── sampling/
    │   ├── __init__.py
    │   ├── base_decoding.py      # Autoregressive baseline generation
    │   └── speculative_decoding.py  # Speculative decoding with rejection sampling
    ├── ngram_assisted/
    │   ├── __init__.py
    │   ├── ngram_storage.py      # N-gram storage implementations (single + multi-level)
    │   └── ngram_assisted.py     # NASD generation algorithm
    └── utils/
        ├── __init__.py
        ├── logits_processor.py   # Sampling strategies (greedy, top-k, nucleus, etc.)
        ├── caching.py            # KV-cache pruning for rejected drafts
        └── printing.py           # Color-coded debug visualization
```

**Why this structure?** This is an inference/benchmarking tool that compares multiple decoding strategies. The `src/` directory groups code by responsibility: `sampling/` contains the generation algorithms, `ngram_assisted/` contains the NASD-specific logic, and `utils/` provides shared infrastructure. The `scripts/` directory provides a clean entry point, and `config/` documents the default settings.

---

## Configuration

The default parameters are defined in `config/default.yaml` and can be overridden via CLI arguments or slash commands at runtime.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--device` | Compute device (`cuda` or `cpu`) | `cuda` |
| `--target` | HuggingFace model ID for target model | `meta-llama/Llama-3.2-3B-Instruct` |
| `--drafter` | HuggingFace model ID for drafter model | `meta-llama/Llama-3.2-1B-Instruct` |
| `--no-quantize-target` | Disable int8 quantization for target | `false` |
| `--no-quantize-drafter` | Disable int8 quantization for drafter | `false` |

### Runtime Slash Commands

| Command | Description | Default |
|---------|-------------|---------|
| `/gamma <n>` | Draft tokens per speculative step | `4` |
| `/length <n>` | Maximum new tokens to generate | `35` |
| `/processor <name> [args]` | Sampling strategy (see below) | `greedy` |
| `/speculative` | Toggle speculative decoding | `on` |
| `/ngram` | Toggle n-gram assisted generation | `on` |
| `/target` | Toggle baseline autoregressive | `on` |
| `/drafter` | Toggle drafter-only generation | `off` |
| `/cache` | Toggle KV-cache (experimental) | `off` |
| `/chat` | Toggle chat template | `on` |
| `/debug` | Toggle debug visualization | `off` |
| `/set_ngramstorage <basic/onelevel> <n>` | Change n-gram storage type and order | `basic 3` |
| `/top_k_filler <n>` | Top-k tokens for n-gram enrichment | `3` |
| `/reset_in_between` | Toggle n-gram reset between prompts | `on` |
| `/clear` | Clear the screen | — |
| `/quit` | Exit the CLI | — |

### Sampling Strategies

```
/processor greedy 1.0                    # Greedy (deterministic)
/processor multinomial 0.8               # Multinomial with temperature
/processor topk 0.8 50                   # Top-k sampling (temp, k)
/processor nucleus 0.8 0.9              # Nucleus/top-p (temp, p)
/processor topknucleus 0.8 50 0.9       # Combined top-k + nucleus (temp, k, p)
```

---

## Detailed Usage

### Step-by-Step Guide

1. **Install dependencies** — `pip install -r requirements.txt`
2. **Configure models** — Choose target/drafter models via CLI arguments (must share the same tokenizer and vocabulary)
3. **Launch the CLI** — `python scripts/run_cli.py --device cuda`
4. **Adjust parameters** — Use slash commands to set gamma, generation length, sampling strategy
5. **Enter prompts** — Type any text prompt to run all enabled strategies
6. **Compare results** — Review throughput (tokens/s), acceptance rates, and output quality

### Understanding the Output

- **Acceptance rate**: Fraction of draft tokens accepted by the target model. Higher is better — it means the drafter closely matches the target's distribution.
- **Throughput**: Characters per second. Compare speculative/NASD throughput against the baseline to see the speedup.
- **Throughput increase**: Percentage comparison between strategies (e.g., speculative vs. baseline).

### Debug Mode

Enable with `/debug` to see color-coded visualization of each speculative step:
- **Green**: Accepted draft tokens
- **Red**: Rejected draft tokens
- **Blue**: Token sampled from the corrected distribution

### Tips

- Under **greedy decoding**, speculative decoding produces output identical to baseline autoregressive — the speedup is "free"
- Higher **gamma** values attempt more drafts per step but may lower acceptance rates
- **N-gram order** (`/set_ngramstorage basic <n>`) of 3-5 works well for most use cases
- The **cache** feature is experimental and may produce errors with some models

---

## References

- [Speculative-Decoding repository by romsto](https://github.com/romsto/Speculative-Decoding) — Original implementation
- [Fast Inference from Transformers via Speculative Decoding (Leviathan et al., 2023)](https://proceedings.mlr.press/v202/leviathan23a.html) — Foundational paper

---

## License

This project follows the license terms of the [original Speculative-Decoding repository](https://github.com/romsto/Speculative-Decoding).

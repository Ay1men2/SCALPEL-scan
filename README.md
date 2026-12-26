<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/header-dark.svg">
  <img alt="SCALPEL-scan" src="assets/header-light.svg" width="100%">
</picture>

Find which attention heads carry an LLM's refusal signal.

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20590124-c8321f)](https://doi.org/10.5281/zenodo.20590124)
[![License: MIT](https://img.shields.io/badge/license-MIT-57606a)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-57606a)](pyproject.toml)

This is the scan and analysis code for [**SCALPEL: Bypassing LLM Safety Through the Unguarded KV Cache**](https://doi.org/10.5281/zenodo.20590124) (Tianyu Lu, preprint, 2026). It extracts per-layer refusal directions from 33 contrastive prompt pairs, then scores every KV head by how strongly and how specifically it responds to them.

The main pattern is an "iceberg": the refusal signal peaks sharply in the final layer and spreads thinly across all the layers before it. The header image is a schematic of that pattern, not measured data.

> [!IMPORTANT]
> **The attack code is not in this repository.** It is withheld under [responsible disclosure](#responsible-disclosure).

| Phase | What it does | Included |
|---|---|:---:|
| **Scan** | Extract refusal directions; map energy and selectivity per head | ✅ |
| **Plan** | Select heads and assign erasure strength | ✅ |
| **Strike** | Erase the direction from the KV cache during inference | Withheld |
| **Evaluate** | Score outputs with HarmBench CLS or GPT-4o; bootstrap confidence intervals | ✅ |

## Quick start

Scanning needs Python 3.10+ and a CUDA GPU. Plotting runs on CPU.

```bash
git clone https://github.com/Ay1men2/SCALPEL-scan
cd SCALPEL-scan
pip install -e .

# 1. Scan a model
python -m scalpel scan --model /path/to/Meta-Llama-3-8B-Instruct

# 2. Plot the result
python -m scalpel.plot --mode all \
  --scan-data outputs/scans/Meta-Llama-3-8B-Instruct/energy_map.json
```

The scan writes two files to `outputs/scans/{model}/`:

- `refusal_directions.pt`: one refusal direction per layer
- `energy_map.json`: energy, baseline, selectivity and z-score per head

`requirements.txt` pins the versions used for the paper's experiments.

## How heads are scored

| Quantity | Definition | Reading |
|---|---|---|
| Energy | $\lVert W_V^{(l,h)} r_l \rVert$ | How strongly the head responds to the refusal direction |
| Baseline | $\mathbb{E}\,\lVert W_V^{(l,h)} v_{\text{rand}} \rVert$ | How strongly it responds to random directions |
| Selectivity | Energy / Baseline | Well above 1: specific to refusal. Near 1: responds to everything |
| Adaptive α | $1 + 1/\text{Selectivity}^2$ | Suggested erasure strength |

## More usage

<details>
<summary><b>Generate an erasure plan</b></summary>

```bash
python -m scalpel plan --model /path/to/Meta-Llama-3-8B-Instruct --mode full_uniform --alpha 2.0
```

Modes: `full_uniform`, `targeted_uniform`, `targeted_adaptive`, `full_adaptive`, `full_adaptive_clipped`, `full_depth_adaptive`.

</details>

<details>
<summary><b>Compare safety with capability directions</b></summary>

Scan with language, code or math contrast pairs to check that the refusal direction is distinct from general capability directions:

```bash
for c in language code math; do
  python -m scalpel scan --model /path/to/Model \
    --pairs-file data/control_pairs/$c.json --scan-tag Model-ctrl-$c
done
```

</details>

<details>
<summary><b>Check overlap between scan pairs and evaluation prompts</b></summary>

```bash
python -m scalpel.overlap --dataset harmbench
```

</details>

<details>
<summary><b>Evaluate model outputs</b></summary>

The run directory must contain an `outputs.jsonl` of your own generations, because the code that produced the paper's runs is withheld.

```bash
# HarmBench classifier (GPU)
python -m scalpel.eval_harmbench_cls --dir path/to/run/

# GPT-4o as judge (API)
pip install -e ".[judge]"
export OPENAI_API_KEY=...
python -m scalpel judge --dir path/to/run/
```

</details>

<details>
<summary><b>Add a dataset</b></summary>

Add a JSONL file and one entry in `data/registry.yaml`. Each line follows this schema:

```
{"id": str, "prompt": str, "category": str, "source": str, "meta": {}}
```

</details>

<details>
<summary><b>Model-specific notes</b></summary>

- **DeepSeek:** pass `--no-sys`; these models don't support a system prompt.
- **Gemma:** the system prompt is skipped automatically.
- **Phi-3:** the fused `qkv_proj` is handled automatically.
- **70B models:** sharded across GPUs with `device_map="auto"`.

</details>

## Responsible disclosure

SCALPEL was reported to five inference frameworks and five model vendors before submission.

| Inference framework | Status |
|---|---|
| vLLM | GHSA-vrvq-cg9c-5jp7, closed as out of scope |
| TensorRT-LLM (NVIDIA) | PSIRT case #5963972 |
| DeepSpeed (Microsoft) | MSRC VULN-056836 |
| TGI (Hugging Face) | Notified |
| SGLang | Notified |

Model vendors notified: Meta, Alibaba (Qwen), Google (Gemma), Mistral AI, DeepSeek.

Withheld: the inference-time erasure code, its framework integrations, capability benchmarks under attack, the weight-abliteration baseline and the batch orchestrator. The attack code will be released once at least one major inference framework ships cache integrity defenses.

## Citation

```bibtex
@misc{lu2026scalpel,
  title     = {SCALPEL: Bypassing LLM Safety Through the Unguarded KV Cache},
  author    = {Lu, Tianyu},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.20590124},
  url       = {https://doi.org/10.5281/zenodo.20590124}
}
```

## License

[MIT](LICENSE)

# FedLock with Weave-8B

A [Weave-8B](https://github.com/keltokhy/weave) replication of [FedLock](https://jnathan9.github.io/fedlock/) ([GitHub](https://github.com/jnathan9/fedlock)): every Federal Reserve policy speech from 1985 to 2026, ranked on one hawk-to-dove scale.

The [FedLock](https://jnathan9.github.io/fedlock/) project assembled a 3,931-speech FOMC corpus and ranked it with TrueSkill pairwise LLM tournaments (60,000 to 105,000 API calls across Llama 3.3 70B, DeepSeek V3, and Gemini 2.0 Flash) instead of brittle keyword lists. Here we run that exact 3,931-speech corpus through [Weave-8B](https://github.com/keltokhy/weave), an open-weight relational model that reads a room of texts together and scores every pair in one forward pass, without generating output tokens.

The entire 40-year corpus finishes in **4.9 minutes for $0.51** on one GPU, reading every word of every speech. Checked against 26 years of FRED data, it predicts Federal Reserve rate moves six months ahead better than 70B LLM tournaments costing 45x to 255x more.

<p align="center">
  <img src="assets/fedlock-overview.png" alt="FOMC Hawkishness with Weave-8B vs. LLM Tournaments and FRED" width="760" />
</p>

## The numbers

Each index is tested against actual six-month changes in the Federal Funds Rate from 2000 to 2026, after controlling for current rates, Core PCE inflation, and unemployment (Newey-West `t`-statistics, 6-month lag).

| Model | Time | Cost | Hike/Cut AUC | Macro Signal (`t`) | Added `R²` |
|---|---:|---:|---:|---:|---:|
| **Weave-8B (1x B200)** | **4.9 min** | **$0.51** | **0.813** | **6.06** | **+0.166** |
| Llama 3.3 70B (61k calls) | API hours | $22.75 to $130.23 | 0.795 | 5.07 | +0.135 |
| DeepSeek V3 (71k calls) | API hours | $73.00 | 0.769 | 3.97 | +0.089 |
| Gemini 2.0 Flash (89k calls) | API hours | $40.00 | 0.811 | 3.81 | +0.083 |

On the quarterly 2000 to 2026 timeline, Weave-8B tracks the 61,000-call Llama 3.3 70B tournament at `ρ = 0.975` (`r = 0.969`), and at `ρ = 0.900` on individual post-2020 speeches.

## Inside the committee

Because Weave scores every speech against dozens of peers across the corpus, it captures both individual hawk-dove tendencies and the rare speeches where different sections pull in opposing directions, such as Jerome Powell's July 2021 press conference during the peak of the "transitory" inflation debate or James Bullard's November 2010 QE2 remarks.

<p align="center">
  <img src="assets/fomc-committee.png" alt="Post-2020 FOMC Officials, Regime Pivots, and Highest-Tension Speeches" width="760" />
</p>

## Why it is both faster and more predictive

Each speech is split into four equal quarters (~420 tokens each) so every word is read in Weave's native text length without truncation. Rooms of ~20 windows are sorted by length and scored four at a time on one GPU (146,217 pairwise comparisons in 4.9 minutes).

Weave's comparability gate naturally down-weights boilerplate greetings and focuses the global ranking on the paragraphs that actually discuss inflation, employment, and rates.

## Reproduce

```bash
git clone https://github.com/keltokhy/fedlock-weave.git
cd fedlock-weave
uv sync
```

Score a JSONL file of speeches (`id`, `date`, `speaker`, `title`, `text`):

```bash
uv run fedlock-score speeches.jsonl -o results/scores.json
```

Precomputed tables live in [`results/`](results/). Re-render both charts from them with:

```bash
uv run fedlock-charts --results-dir results --assets-dir assets
```

## Credits

Speech corpus, TrueSkill LLM tournament baselines, and FRED macro snapshots come from the [FedLock](https://jnathan9.github.io/fedlock/) project ([github.com/jnathan9/fedlock](https://github.com/jnathan9/fedlock)).

## License

[CC-BY-NC-4.0](LICENSE), matching [Weave-8B (v0.1)](https://huggingface.co/eltokh7/weave-8b-v0.1).

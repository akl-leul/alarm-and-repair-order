# Is the Alarm Real, and Which Comes First?

Code and results for the study *Is the Alarm Real, and Which Comes First? A Probabilistic Analysis of Cryptographic Misuse Detection and Post-Quantum Repair Order* by Leul A. Kassahun.

The study is mathematical. It asks two questions:

1. When a tool reports misused cryptography in source code, how likely is the report to be real?
2. Which finding should be repaired first before a quantum computer can break it?

It contains no new detector and no new measurement of a detector. Figures about existing tools are computed from published tables, and the ordering rules are compared in a simulation.

## Main results

| Question | Result |
|---|---|
| Precision of a language model with an engineered prompt on CryptoAPI-Bench (77% of cases insecure) | 93% |
| Precision of the same detector if 5% of code locations are insecure | 17% |
| Majority of repeated queries, as their number grows | tends to the share of cases answered correctly more often than not |
| A second automated check lowers expected cost | only if the precision of the first stage is below a threshold set by the costs |
| Ordering index with the probability that a finding is real, mean loss above the optimum | 0.11% to 0.14% |
| The same index without that probability | 11% to 12% |

The ordering results come from simulated lists of findings with assumed distributions. They do not describe any real organisation.

## Contents

| Path | Content |
|---|---|
| `experiments/01_checks.py` | numerical check of each proposition, by simulation or exhaustive search |
| `experiments/02_analysis.py` | calculations from published results, the ordering simulation and the figures |
| `data/checks_output.txt` | output of the checks |
| `data/results.json` | the numbers reported in the study |
| `data/analysis_output.txt` | printed output of the analysis |
| `figures/` | the three figures, as PDF and PNG |

## Reproducing the results

Python 3.10 or later:

```bash
pip install -r requirements.txt
python experiments/01_checks.py
python experiments/02_analysis.py
```

Both scripts use fixed random seeds. `02_analysis.py` overwrites `data/results.json` and the files in `figures/`.

## Sources of the published numbers

Nothing is downloaded. The counts are typed into `02_analysis.py` from:

- E. Firouzi, M. Ghafari and M. Ebrahimi, *ChatGPT's Potential in Cryptography Misuse Detection: A Comparative Analysis with Static Analysis Tools*, ESEM 2024, [arXiv:2409.06561](https://arxiv.org/abs/2409.06561), Table 3.
- S. Afrose, Y. Xiao, S. Rahaman, B. P. Miller and D. Yao, *Evaluation of Static Vulnerability Detection Tools With Java Cryptographic API Benchmarks*, IEEE Transactions on Software Engineering 49(2), 2023, [arXiv:2112.04037](https://arxiv.org/abs/2112.04037), Table 4.

## Licence

The code and results in this repository are released under the MIT Licence.

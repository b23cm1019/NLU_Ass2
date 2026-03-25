# Task-3 Qualitative Analysis

## Overview

The three models now produce broadly similar quantitative scores, so the main
differences show up in name realism and failure modes rather than in novelty
alone.

## Vanilla RNN

Representative plausible samples:
- `araan`
- `nishajee`
- `amanv`
- `aanina`
- `aruti`
- `javani`
- `arpan`
- `kriansh`

Observed failure modes:
- blends two familiar name fragments into a slightly awkward hybrid, for example
  `dhagiansh` or `sushinaanya`
- occasional character insertions near the end, for example `dhamiav`
- sometimes produces names that look pronounceable but not clearly real, such as
  `aspiivee` or `shaeta`

Interpretation:
- the vanilla RNN learns local character transitions reasonably well
- outputs are often readable, but it has weaker long-range consistency than the
  other two models

## BiLSTM

Representative plausible samples:
- `pranit`
- `mala`
- `kush`
- `jendra`
- `srilata`
- `charan`
- `vini`

Observed failure modes:
- short names can become too abrupt, for example `shma` or `bvar`
- sometimes introduces unusual clusters, such as `gubabhaa`
- can over-compose frequent training fragments into hybrid names like
  `yushimani` or `kridhish`

Interpretation:
- after correcting the training objective, BiLSTM is no longer unrealistically
  perfect and now behaves like a competitive but not dominant model
- it tends to make smoother prefixes than the vanilla RNN, but its endings are
  still inconsistent in some samples

## RNN With Attention

Representative plausible samples:
- `rutan`
- `pradhata`
- `binila`
- `ramani`
- `aaraj`
- `raviki`

Observed failure modes:
- some outputs are still hybridized or noisy, for example `durusaj`,
  `aarianyj`, or `lunuita`
- a few names become over-extended by frequent suffix patterns, such as
  `dhimaanda`
- attention helps preserve broader structure, but it does not fully eliminate
  spelling artifacts

Interpretation:
- the attention model gives the best novelty in the current evaluation and often
- produces balanced name lengths
- it usually captures longer-range structure slightly better than vanilla RNN,
  but qualitative gains over BiLSTM are modest rather than dramatic

## Overall Comparison

- `RNN`: best tuned with a smaller hidden size and higher learning rate, giving
  a lightweight baseline with readable but still hybridized outputs
- `BiLSTM`: best tuned configuration improved novelty and diversity, but its
  generated names remain the least natural-looking of the three tuned models
- `Attention`: strongest balance between quantitative metrics and plausible
  structure, though it still produces synthetic fragments in some samples

## Report Angle

The qualitative discussion should emphasize that high novelty alone is not
enough. All three models can generate unseen names, but realism depends on how
well each model preserves pronounceable character patterns and avoids fragment
stitching.

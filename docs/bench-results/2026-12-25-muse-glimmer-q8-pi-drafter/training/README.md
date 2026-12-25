# Tuning the drafter

The drafter `dflash-Muse-Glimmer-1.5-30B-Pi-Q4_0.gguf` came from these scripts. They are kept as a record, not as a tool.

1. `collect.cpp` is the replay bench with a recorder. It needs the edits in `collect-edits.txt`. `gen` samples replies and writes, for
   each one, the drafter's context rows and the target's 48 likeliest tokens. `BACK=8192` keeps that many rows of the prompt.
2. `train.py` trains LoRA weights (rank 64), the norms and the selector. The loss is the expected number of accepted tokens.
   Used: `win=8128 epochs=2 lr=4e-4 anchors=32 q4=1`, after two shorter runs on fewer replies. PyTorch 2.14.1 for ROCm 7.2, both cards.
3. `vocab.py 3000 ids.npy` picks 65536 of the 202048 tokens: those seen in the training sessions and in code, then the Chinese ones,
   then the lowest ids. The drafter never drafts the others; the target still produces them, and copied text may hold them.
4. `export.py weights.pt out.gguf 8128 Q4_0 Q4_0 ids.npy` writes the drafter with its own Q4_0 copy of those rows of the output matrix. `fc.weight` is Q4_0 too.

# Fitting the candidate scores

`scores.py` makes `engine/src/split/glimmer/gl_draft_net.hpp`, the network that says how likely each draft is. Its data are replies the
drafter was not tuned on, drawn with `gen` and seed 1000, with the drafter's tables (`tables` of the replay bench) and a record of the
verify passes (`.pass`; that recorder is not kept here). Used: 9776 rows from 13 turns of real sessions and 72711 rows from 150 turns
of sandbox sessions, 32 units, 16 epochs. Fit it again when the drafter changes.

The target checks every token, so the drafter changes the speed and not the text.

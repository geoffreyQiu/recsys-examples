# Complete FP8 transport comparison

The comparison covers S/M/L, batch sizes 1, 2, 4, 8, 16 and 32, and all 25 measured histories at 1,024 candidates. Every basic CPU verbs and raw GDAKI per-tile latency comes from the installed follow-up release. The 96 transport observations from the compact 48-shape holdout are carried over verbatim. Job 6865335 measured the remaining 804 observations over InfiniBand on Eos, using the same frozen CPU and secondary policy files. At shapes outside the compact transport overrides the dispatcher selects the preceding release’s default for that shape and transport.

For each observation the verification checks the installed selector at every captured layer, the transport wait tag, the binary and register budgets, three blocks of physical host-wall timings and byte-for-byte input/payload/score receipts against the primary CPU-tile holdout. Means weight the three blocks equally. In the new rows the prior-release and register-ablation fields are empty because only the installed request was timed.

[Measurements](transport-heldout.csv) · [Per-block receipts](transport-heldout-blocks.csv) · [Raw archive](transport-archive.csv)

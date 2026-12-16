\# Bug Diary — Anoushey Khushal (Data \& Width Sweep)



| # | Symptom | Cause | Fix |

|---|---|---|---|

| 1 | CPU latency did not increase with width (α=1.0 at 17.6 ms was faster than α=0.75 at 50.5 ms) | Colab's shared 2-core CPU was busy with other work during timing, making single measurements noisy | Re-measured in a fresh runtime (20 warm-up + 100 timed runs); latency now rises with width: 10.98 → 12.05 → 15.95 → 18.01 ms |

| 2 | Output files (assets/, results/) disappeared from Colab | Colab runtime reset after the long training run, which clears local storage | Checkpoints were saved to Google Drive every epoch, so the notebook resumed from them without retraining; outputs downloaded right after |


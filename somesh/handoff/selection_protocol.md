# Checkpoint selection protocol (written before any test-field evaluation)

Recorded 2026-11-02, after the baseline run `runs/final_seed438` finished and before any test field was scored.

* Candidate A = baseline from the handoff: seed 438, Adam lr 1e-3, MSE, crop 256, batch 4, 16 crops/field/epoch,
  max 20 epochs, patience 5. Result: early-stopped at epoch 8, best validation MSE 0.006012 at epoch 3
  (validation MSE oscillated 0.0060-0.0098 between epochs while train MSE kept falling).
* Candidate B (declared now, one only): identical except lr 3e-4, max 40 epochs, patience 10.
  Reason: the oscillation suggests too high a learning rate for batch 4; patience 5 stopped on noise.
* Selection rule: lower mean-over-fields validation MSE (train19, train20, train21) wins. Ties go to A.
  No other candidates. Test fields are evaluated once, only for the winner, after this choice is recorded.

## Outcome (recorded before any test-field evaluation)

* A: best validation MSE 0.006012 (epoch 3 of 8, early stopped), sha256 49edb719c8b5a4dedbce4cc2af5690e761473460a1c6d50f681787c285e2b0c7
* B: best validation MSE 0.004464 (epoch 17 of 27, early stopped), sha256 507153e124122063e823fce57ffe9abe43f4ddf7b2ea11cc8dc55f5cb8394230
* Selected: **B** (lower validation MSE). Frozen checkpoint: /Users/somesh/Desktop/financial softwares/csds438/virtual-staining-hpc/somesh/runs/candidateB_lr3e-4_seed438/best_epoch017.pt
* Validation remained noisy in B as well (spikes at epochs 3, 10, 24-25, mostly the blue channel); recorded as a limitation.

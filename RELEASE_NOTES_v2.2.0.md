# v2.2.0 — Third revision

- New title: "Point estimate methods for market-based bilevel transmission expansion planning under wind uncertainty: admissibility, placement bias and exact plan selection".
- `bilevel_row.py --swap`: Hong's sets with the Cholesky ordering reversed.
- `run_all.py --revision3` (30 steps, about 15 h on an i7-7700): reversed ordering in 12 cases; lower shedding price in the remaining 7 cases (now all 13); exact optima of Garver's system for r = -0.75, +0.75 and zero prices (all 7 Garver cases now exact and equal to the reference plan); 6-h run of the exact RTS-24 problem with r = -0.5 (incumbent = reference plan, gap about 25%).
- Results and logs: `results/*rev3*`.

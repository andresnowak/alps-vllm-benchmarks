<!--
Instructions for the analysis agent, for the whole loop. Each analysis reads this file again, so
you can change it at any time; the next analysis follows the new text. Text inside these comment
marks is not sent. Write what you want in plain words, for example:

- Optimize Chonk FP8 for general serving; the 20-40 tok/s per user band matters most.
- Do not use more than 4 nodes per job, and prefer one-node layouts.
- Try settings before layouts; leave MTP alone for now.

For one line of experiments only: harness.py propose ... --instructions "...".
-->

Goal for this loop: improve the Pareto frontier on TTFT and ITL at many concurrencies, including
high ones. At each load (closed-loop concurrency up to c1024, Poisson rates up to r100), lower
mean TTFT and P99 ITL, and keep points within the targets (TTFT < 2 s, P99 ITL < 50 ms) up to the
highest concurrency you can. The high-concurrency end (20-40 tok/s per user) matters as much as
the low one: say for each proposal which loads it should improve, and by how much.

Use at most 8 nodes per job, and at most 8 nodes for all of the loop's jobs together. Prefer
1- and 2-node layouts.

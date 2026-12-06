## What changed

<!-- One paragraph. Link the issue: Closes #123 -->

## Why

<!-- The question this lets someone answer. -->

## Evidence

<!--
Every measurement-affecting PR needs evidence. Paste the command and the row(s):

    $ edge6g bench --device cuda --dtype float16 --snr 10 --iters 50 --graph
    cuda  float16  10  4.221  0.219  4.1  0.2080  0.1996  0.1931

If this changes a measurement path, you must also regenerate results/ with
`python scripts/measure.py` and update the README table in the same PR.
-->

```bash
# command
```

```text
# output
```

## Checklist

- [ ] `ruff check .` passes
- [ ] `pytest` passes
- [ ] New behaviour has a test (or a stated reason it cannot be tested in CI)
- [ ] If a measurement changed, `results/` and the README table were regenerated
- [ ] Commits are signed off (`git commit -s`)

## Honesty check

- [ ] No unsupported device or dtype silently falls back to something else
- [ ] Any number I added reports its latency and peak memory, not accuracy alone
- [ ] Limitations I introduced are written down, not omitted

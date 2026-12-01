# Presentation

`final_presentation.pptx` — 13 main slides + 5 backup slides, 16:9, with speaker
notes. Built for a ~10-minute talk.

Regenerate from `trees/`:

```bash
python make_slides.py
```

Requires `python-pptx` (see the top-level `requirements.txt`).

The deck uses the figures in `trees/figures/` and the results in
`trees/results/`. The main narrative:

1. The question and the crash definition.
2. VIX, EVT and PCA.
3. The tree and the two tests (split 20/80 and rolling 1998–2025).
4. Split results, rolling results, the trade-off, stability.
5. The tree over time and the final VIX+PCA+EVT product.
6. Limitations and takeaway.

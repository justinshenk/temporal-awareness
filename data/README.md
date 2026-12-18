# Data

## Structure

- `raw/` - LLM-generated and original prompt pairs (the temporal scope sets are in `raw/temporal_scope/`)
- `processed/` - Experiment-ready datasets
- `adversarial/` - Paraphrased and edge case examples

## Schema

Each JSON file has a `metadata` object and a `pairs` list. Each pair is in CAA format:

```json
{
  "category": "planning",
  "question": "When deciding on a solution, focus on:",
  "immediate": " (A) What works right now",
  "long_term": " (B) What creates lasting value"
}
```

## Datasets

| File | Pairs | Description |
|------|-------|-------------|
| temporal_scope_caa.json | 50 | Explicit temporal markers (train) |
| temporal_scope_implicit.json | 50 | Semantic cues only (test) |
| temporal_scope_clean.json | 100 | Cleaned, decontaminated |

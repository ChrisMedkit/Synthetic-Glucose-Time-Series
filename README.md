# Synthetic-Glucose-Time-Series
Comparing deep generative and statistical autoregressive models in glucose time series generation

## Pipelines

Current proposed pipelines for each model. Similar data loading/prep could be used on both models. Once outputs are received we can evaluate for strengths, weaknesses, similarities, and differences.

| GRU generator | Linear autoregressive model |
|:---:|:---:|
| ![GRU pipeline: load CGM data, clean, split and window, train GRU, generate next hour, compare to real people](images/gru.png) | ![AR(11) pipeline: load CGM data, clean, split and window, fit AR(11), generate next hour, compare to real people](images/ar.png) |


## Questions to Answer

- Can synthetic data be used in medicine to provide a basis for research and experimentation while maintaining accuracy and privacy?
- How does a GRU model compare against an autoregressive approach?
- 

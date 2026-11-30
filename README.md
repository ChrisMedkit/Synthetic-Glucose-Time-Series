# Synthetic-Glucose-Time-Series
Comparing deep generative and statistical autoregressive models in glucose time series generation

## Pipelines

Current proposed pipelines for each model. Similar data loading/prep could be used on both models. Once outputs are received we can evaluate for strengths, weaknesses, similarities, and differences.

| GRU generator | Linear autoregressive model |
|:---:|:---:|
| ![GRU pipeline: load CGM data, data cleaning, train GRU, generate traces, evaluate vs real](images/gru_pipeline.svg) | ![AR(p) pipeline: load CGM data, data cleaning, fit AR(p) per person, generate traces, evaluate vs real](images/ar_pipeline.svg) |


## Questions to Answer

- Can synthetic data be used in medicine to provide a basis for research and experimentation while maintaining accuracy and privacy?
- How does a GRU model compare against an autoregressive approach?
- 

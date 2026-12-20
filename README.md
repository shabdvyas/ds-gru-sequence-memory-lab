# Ds Gru Sequence Memory Lab

![Python](https://img.shields.io/badge/Python-3.x-blue)

A GRU implemented from scratch with update/reset gates, evaluated on sequence classification where an early signal must survive long noisy lags.

## Features

- Explicit update gate, reset gate, candidate state, and interpolation update
- Negative update-gate bias so the cell defaults to remembering
- Closed-form ridge readout on the final hidden state for classification
- Accuracy and MAE reported for memory lags 5, 15, 30, and 60
- Next-step signal prediction check and a per-step gate trace

## How to run

```bash
python3 ds_gru_sequence_memory_lab.py
```

## Author

Shabd Vyas — AI Engineer

Website: https://shabdvyas.in

LinkedIn: https://www.linkedin.com/in/shabdvyas

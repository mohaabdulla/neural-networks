# Neural Networks Exercises

This repository contains standalone Python solutions for exercises 1 to 5 and a
`requirements.txt` for exercise 0.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Files

- `exercise_1.py`: single neuron with sigmoid activation
- `exercise_2.py`: three-neuron network with forward propagation
- `exercise_3.py`: custom binary log loss compared with `sklearn.metrics.log_loss`
- `exercise_4.py`: forward propagation on the exam dataset and log loss
- `exercise_5.py`: regression output layer and MSE on the physics dataset

Run any exercise with:

```bash
python3 exercise_4.py
```

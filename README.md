# Deep-Neural-Networks-for-Data-Analysis-Project

## Phase 2:

#### What’s there:
- [A] Setup of a project environment (hopefully with GPU support) [Kaggle Notebooks/Google Colab/your local machine] [1]
- [B] Coding the base model and training code [1]
- [C] Coding useful training infrastructure (logging results with e.g. Tensorboard, selecting and logging hyperparameters with e.g. Hparams (hyperparameter_tuning_with_hparams) or wandb.ai site or similar) [1, 2]
- [D] first run training (try to overfit to one train data batch – sanity check that training works), log progress & results dumped to easily searchable files (like plain txt) [1]
- [E] Demo application - where some test data can be inserted (live test data; alternatively some preexisting test data can be selected and loaded) and the model does its task and the result is presented back to the user [2]

#### How to get points (max. 15): upload project code and logs from the sanity run to eNauczenie site, pdf or presentation is not needed in this phase
- [C] Logging support [2 pts] [1]
- [C] Saving/Checkpointing support [2 pts] [2]
- [C] Hyperparameters selection logging [2 pts] [1]
- [B] Building the model (correct architecture and loss) [3 pts] [1]
- [D] Logs from a sanity check [2 pts] [1]
- [E] Demo application [4 pts] [2]

#### DEADLINE: 20.11.2026

#### Division
- Klaudia [1]
- Mateusz [2]

### Sanity-run result

The sanity check trained the model on one fixed training batch for 60 epochs on a Tesla T4 GPU.

| Metric | Result |
|---|---:|
| First weighted cross-entropy loss | 1.1656 |
| Final weighted cross-entropy loss | 0.0022 |
| Final training accuracy | 1.0000 |

The loss decreased strongly and accuracy reached 100%, confirming that the data pipeline, model, weighted loss, optimiser, backpropagation, and logging work correctly. This is a pipeline verification only, not a generalisation result.

### How to run?

simple reproduction of the sanity run
```bash
!python -m src.train --config configs/base.yaml --mode sanity --run-name sanity_v1
```
go through ```\notebooks\run_instruction.ipynb``` to reproduce all the steps: sanity run, first training run -> app demo

## Phase 3:

#### What’s there:
- Experimentation that aims to reach the goal of the project (e.g. steps similar to the ones presented in the above chart) [?]
- Compare you solution to baseline solution(s) [?]

#### How to get points (max. 25): upload final project code, logs from the best run and final presentation (max. 10 min) to eNauczenie site.
- Final code [3 pts] [?]
- Logs from the best run [2 pts] [?]
- Final presentation: [20 pts] [?]
  - Live demo [?]
  - Evidence of effort put into the project (results, logs, descriptions, conclusions) [grading here depends on character and difficulty of the tackled problem and, especially, on students’ understanding of applied methods and results] [?]

#### DEADLINE: 14.12.2026

#### Division
- Klaudia [1]
- Mateusz [2]

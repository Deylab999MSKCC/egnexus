# configs/

Edit a config here, then point a pipeline script at it. Two kinds of config:

## Training configs (`configs/train_*.yaml`)

One per training run. Defines a `run_name`, the feature matrix path, and the
pos/neg label files. All steps of the pipeline read from the same training
config, so paths only ever need to be set in one place.

Template: `train_example.yaml`. Copy it and edit:

    cp configs/train_example.yaml configs/train_strict.yaml
    # edit configs/train_strict.yaml with your paths

## Eval configs (`configs/eval_*.yaml`)

One per evaluation suite. Names a training run to evaluate, then lists
multiple label sets to compare against. A single eval config can drive
many evaluations in one go.

Template: `eval_example.yaml`. Copy it and edit:

    cp configs/eval_example.yaml configs/eval_strict_compare.yaml
    # edit configs/eval_strict_compare.yaml with your label sets

## Why YAML configs and not CLI flags?

So you only edit paths in *one* place. With YAML configs:

  - All five pipeline steps for a training run read from the same file
  - Switching between experiments = passing a different config path
  - Configs get copied into run dirs for reproducibility
  - You can keep many configs side by side in this directory

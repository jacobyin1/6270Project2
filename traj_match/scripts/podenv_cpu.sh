# CPU-only pod env, for small correctness tests that should not wait behind a full GPU queue.
# Same venv recipe as podenv.sh minus every GPU step: no nvidia-smi probe, no bad-GPU check, no CUDA
# device report. The image's torch is a CUDA build but runs fine on CPU.
set -e
python3 -m venv --system-site-packages /tmp/tmv
# wandb is imported unconditionally by DeFoG's src/utils.py, so it is required even with WANDB_MODE=disabled.
/tmp/tmv/bin/pip install -q --disable-pip-version-check rdkit torch_geometric hydra-core omegaconf \
  pytorch_lightning torchmetrics overrides imageio networkx pandas wandb 2>&1 | tail -2
/tmp/tmv/bin/python -c "import torch, torch_geometric, rdkit; print('podenv_cpu torch', torch.__version__, 'pyg', torch_geometric.__version__, 'rdkit', rdkit.__version__, 'threads', torch.get_num_threads())"

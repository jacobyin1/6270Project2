# Traj_Match pod env: local-disk venv layered on the vllm image (torch from image). Never build on NFS.
set -e
UUID=$(nvidia-smi --query-gpu=uuid,pci.bus_id --format=csv,noheader)
echo "podenv gpu: $UUID"
# Known-bad node2 A5000 (bus D6) corrupts training (NaN) -> refuse it; caller resubmits on exit 97.
if echo "$UUID" | grep -qi "GPU-a51c4d78-0850-23da-4b7b-dbfe3d66d270"; then echo "BAD GPU node2-D6, refusing"; exit 97; fi
python3 -m venv --system-site-packages /tmp/tmv
/tmp/tmv/bin/pip install -q --disable-pip-version-check rdkit torch_geometric hydra-core omegaconf pytorch_lightning torchmetrics overrides imageio networkx fcd_torch wandb pandas matplotlib seaborn 2>&1 | tail -3
# No `pip install -e .`: DeFoG and DiGress both expose a top-level package named `src`, so installing either
# would shadow the other. Jobs set PYTHONPATH to the repo they run instead (see scripts/sub.sh callers).
/tmp/tmv/bin/python -c "import torch, torch_geometric, rdkit, pytorch_lightning as pl; print('podenv torch', torch.__version__, 'pyg', torch_geometric.__version__, 'rdkit', rdkit.__version__, 'pl', pl.__version__, 'gpu', torch.cuda.get_device_name(0))"

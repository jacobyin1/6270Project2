# Text-transfer pod env: local-disk venv on the vllm image (torch/transformers from the image). Never build on NFS.
# Additive sibling of scripts/podenv.sh -- that file is not modified.
set -e
if command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then
  UUID=$(nvidia-smi --query-gpu=uuid,pci.bus_id --format=csv,noheader); echo "podenv_text gpu: $UUID"
  if echo "$UUID" | grep -qi "GPU-a51c4d78-0850-23da-4b7b-dbfe3d66d270"; then echo "BAD GPU node2-D6, refusing"; exit 97; fi
fi
python3 -m venv --system-site-packages /tmp/txv
/tmp/txv/bin/pip install -q --disable-pip-version-check tokenizers pyarrow safetensors 2>&1 | tail -2
export PATH=/tmp/txv/bin:$PATH
python -c "import tokenizers, pyarrow, numpy; print('podenv_text tokenizers', tokenizers.__version__, 'pyarrow', pyarrow.__version__)"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" 2>/dev/null || true

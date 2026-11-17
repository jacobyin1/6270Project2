import torch

ckpt = torch.load('data/promoter_design/best.sei.model.pth.tar',
                  map_location='cpu', weights_only=False)
sd = {k.removeprefix('module.'): v for k, v in ckpt['state_dict'].items()}
torch.save(sd, 'data/promoter_design/sei_weights.pt')
print(f"{len(sd)} tensors written")

import torch
print(torch.serialization.get_unsafe_globals_in_checkpoint(
    'data/promoter_design/best.sei.model.pth.tar'))

"""
Configuration file for NeuPan.

Developed by Ruihua Han
Copyright (c) 2025 Ruihua Han <hanrh@connect.hku.hk>

NeuPAN planner is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

NeuPAN planner is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with NeuPAN planner. If not, see <https://www.gnu.org/licenses/>.
"""

import torch
import numpy as np
from pathlib import Path

# Patch diffcp compatibility: diffcp >=1.1.5 requires Ps to be a list, not None
import diffcp
_original_solve_only_batch = diffcp.solve_only_batch
def _patched_solve_only_batch(As, bs, cs, cone_dicts, Ps=None, **kwargs):
    if Ps is None:
        Ps = [None] * len(As)
    return _original_solve_only_batch(As, bs, cs, cone_dicts, Ps=Ps, **kwargs)
diffcp.solve_only_batch = _patched_solve_only_batch

device = torch.device("cpu")
time_print = False

def np_to_tensor(array):
        
    if np.isscalar(array):
        return torch.tensor(array).type(torch.float32).to(device)

    return torch.from_numpy(array).type(torch.float32).to(device)

def tensor_to_np(tensor):

    if tensor is None:
        return None

    if isinstance(tensor, np.ndarray):
        return tensor

    tensor = tensor.cpu()
    return tensor.detach().numpy()

def value_to_tensor(value, requires_grad=False):
    
    if value is None:
        return None

    return torch.tensor(value, dtype=torch.float32, requires_grad=requires_grad).to(device)

def to_device(tensor):
    return tensor.to(device)

Project_Root = Path(__file__).resolve().parent.parent

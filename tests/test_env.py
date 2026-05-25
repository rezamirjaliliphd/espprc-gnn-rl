from __future__ import annotations

import torch

from espprc_gnn_rl.data import ESPPRCInstance
from espprc_gnn_rl.env import ESPPRCEnv
from espprc_gnn_rl.graph_utils import normalize_instance_features


def tiny_instance() -> ESPPRCInstance:
    edge_index = torch.tensor(
        [
            [0, 1, 1, 1],
            [1, 0, 2, 3],
        ],
        dtype=torch.long,
    )
    edge_cost = torch.tensor([-1.0, 0.1, -2.0, -0.5])
    edge_res = torch.tensor([[0.5], [0.1], [5.0], [0.5]])
    inst = ESPPRCInstance(
        n_nodes=4,
        source=0,
        sink=3,
        edge_index=edge_index,
        edge_cost=edge_cost,
        edge_res=edge_res,
        res_min=torch.zeros(1),
        res_max=torch.tensor([2.0]),
    )
    return normalize_instance_features(inst)


def test_env_valid_mask() -> None:
    inst = tiny_instance()
    env = ESPPRCEnv()
    env.reset(inst)
    env.step(1)
    mask = env.get_valid_action_mask()
    assert not bool(mask[0]), "source revisit must be masked"
    assert not bool(mask[2]), "resource-violating edge must be masked"
    assert bool(mask[3]), "sink edge should remain valid"


def test_rollout_terminates() -> None:
    inst = tiny_instance()
    env = ESPPRCEnv()
    st = env.reset(inst)
    steps = 0
    while not st.done and steps < 10:
        mask = env.get_valid_action_mask()
        if not bool(mask.any()):
            env.finalize_if_dead_end()
            break
        st = env.step(int(torch.nonzero(mask, as_tuple=False)[0].item()))
        steps += 1
    assert st.done
    assert steps <= env.max_steps


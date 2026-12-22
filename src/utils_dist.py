import torch
import copy
import numpy as np

import torch.nn.functional as F


def distillation_loss(student_logits, teacher_logits, T=2.0):
    student = F.log_softmax(student_logits / T, dim=-1)
    teacher = F.softmax(teacher_logits / T, dim=-1)
    return F.kl_div(student, teacher, reduction="batchmean") * (T * T)


def ema_update(old_state, new_state, beta=0.1, part="full"):
    """
    Exponential Moving Average update:
    θ_global ← (1 - β) θ_global + β θ_new

    Supports partial updates (encoder_only / decoder_only)
    """
    if old_state is None:
        return copy.deepcopy(new_state)

    updated = copy.deepcopy(old_state)

    for k in new_state.keys():
        if not new_state[k].dtype.is_floating_point:
            continue

        if part == "encoder_only" and not k.startswith("encoder."):
            continue
        if part == "decoder_only" and not k.startswith("decoder."):
            continue

        updated[k] = (1 - beta) * old_state[k] + beta * new_state[k]

    return updated

def ema_merge_local_global(local_state, global_state, gamma=0.2, part="full"):
    merged = copy.deepcopy(local_state)

    for k in global_state.keys():
        if not global_state[k].dtype.is_floating_point:
            continue

        if part == "encoder_only" and not k.startswith("encoder."):
            continue
        if part == "decoder_only" and not k.startswith("decoder."):
            continue

        merged[k] = (1 - gamma) * local_state[k] + gamma * global_state[k]

    return merged


def get_encoder_state(state_dict):
    """Extract only encoder.* keys"""
    return {k: v for k, v in state_dict.items() if k.startswith('encoder.')}

def get_decoder_state(state_dict):
    """Extract only decoder.* keys"""
    return {k: v for k, v in state_dict.items() if k.startswith('decoder.')}

def merge_states(base_state, encoder_state=None, decoder_state=None):
    """Merge parts into a full state_dict. Missing parts keep values from base_state."""
    merged = copy.deepcopy(base_state)
    if encoder_state is not None:
        for k, v in encoder_state.items():
            merged[k] = v
    if decoder_state is not None:
        for k, v in decoder_state.items():
            merged[k] = v
    return merged


def average_states(state_list, part="full"):
    """Average a list of state_dicts, optionally only on encoder/decoder."""
    if not state_list:
        return None
    
    avg_state = copy.deepcopy(state_list[0])
    
    for key in avg_state.keys():
        if not avg_state[key].dtype.is_floating_point:
            continue  # skip non-float (e.g., buffers)
        
        # Decide whether to average this key
        if part == "encoder_only" and not key.startswith('encoder.'):
            continue
        if part == "decoder_only" and not key.startswith('decoder.'):
            continue
        # "full" averages everything
        
        stacked = torch.stack([s[key] for s in state_list])
        avg_state[key] = stacked.mean(dim=0)
    
    return avg_state

def compute_average_of_block_models(best_model_paths, part="full"):
    """Load all best block models and average selected part(s)."""
    states = []
    for path in best_model_paths:
        if path is None:
            continue
        checkpoint = torch.load(path, map_location='cpu')
        states.append(checkpoint["model_state"])
    
    if not states:
        return None
    
    avg_part = average_states(states, part=part)
    
    # If partial, merge with the first (or global) model as base
    if part != "full":
        base = states[0]
        if part == "encoder_only":
            return merge_states(base, encoder_state=avg_part)
        elif part == "decoder_only":
            return merge_states(base, decoder_state=avg_part)
    return avg_part

def get_best_block_model(best_model_paths, best_auprc_list, part="full"):
    """Return the best block's model state (full or partial extraction)."""
    if not best_auprc_list or max(best_auprc_list) == 0.0:
        return None
    
    best_idx = np.argmax(best_auprc_list)
    best_path = best_model_paths[best_idx]
    if best_path is None:
        return None
    
    checkpoint = torch.load(best_path, map_location='cpu')
    state = checkpoint["model_state"]
    
    if part == "full":
        return state
    elif part == "encoder_only":
        return get_encoder_state(state)          # only encoder keys
    elif part == "decoder_only":
        return get_decoder_state(state)          # only decoder keys
    
    return state


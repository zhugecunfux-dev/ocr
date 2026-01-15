"""Optimizer utilities."""

import torch
from torch import nn
from torch.optim import Optimizer, Adam, AdamW, SGD
from typing import Dict, Any, Iterable


def create_optimizer(
    model: nn.Module,
    optimizer_name: str = "adamw",
    learning_rate: float = 1e-4,
    weight_decay: float = 0.01,
    adam_beta1: float = 0.9,
    adam_beta2: float = 0.98,
    adam_epsilon: float = 1e-9,
    sgd_momentum: float = 0.9,
    **kwargs,
) -> Optimizer:
    """
    Create optimizer from configuration.

    Args:
        model: Model to optimize.
        optimizer_name: Optimizer name ('adam', 'adamw', 'sgd').
        learning_rate: Learning rate.
        weight_decay: Weight decay coefficient.
        adam_beta1: Adam beta1 parameter.
        adam_beta2: Adam beta2 parameter.
        adam_epsilon: Adam epsilon parameter.
        sgd_momentum: SGD momentum.
        **kwargs: Additional optimizer arguments.

    Returns:
        Optimizer instance.
    """
    # Get model parameters
    params = model.parameters()

    # Create optimizer
    optimizer_name = optimizer_name.lower()

    if optimizer_name == "adam":
        optimizer = Adam(
            params,
            lr=learning_rate,
            betas=(adam_beta1, adam_beta2),
            eps=adam_epsilon,
            weight_decay=weight_decay,
            **kwargs,
        )
    elif optimizer_name == "adamw":
        optimizer = AdamW(
            params,
            lr=learning_rate,
            betas=(adam_beta1, adam_beta2),
            eps=adam_epsilon,
            weight_decay=weight_decay,
            **kwargs,
        )
    elif optimizer_name == "sgd":
        optimizer = SGD(
            params,
            lr=learning_rate,
            momentum=sgd_momentum,
            weight_decay=weight_decay,
            **kwargs,
        )
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")

    return optimizer


def get_parameter_groups(
    model: nn.Module,
    weight_decay: float = 0.01,
    no_decay_keywords: tuple = ("bias", "LayerNorm", "layer_norm"),
) -> list:
    """
    Get parameter groups with different weight decay.

    Args:
        model: Model to get parameters from.
        weight_decay: Weight decay for parameters not in no_decay list.
        no_decay_keywords: Keywords for parameters that should not have weight decay.

    Returns:
        List of parameter groups.
    """
    decay_params = []
    no_decay_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        # Check if parameter should have weight decay
        if any(keyword in name for keyword in no_decay_keywords):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    print(f"Parameter groups: {len(decay_params)} with decay, {len(no_decay_params)} without decay")

    return param_groups

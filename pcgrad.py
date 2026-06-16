"""PCGrad: Projecting Conflicting Gradients for multi-task learning."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
from torch.optim import Optimizer


class PCGrad:
    """
    Reference: Yu et al., "Gradient Surgery for Multi-Task Learning" (2020)
    Adapted from https://github.com/WeiChengTseng/Pytorch-PCGrad
    """

    def __init__(self, optimizer: Optimizer, parameters: list[nn.Parameter] | None = None):
        self._optimizer = optimizer
        self._parameters = list(parameters) if parameters is not None else [
            p for group in optimizer.param_groups for p in group["params"] if p.requires_grad
        ]

    def _collect_grads(self) -> list[list[torch.Tensor | None]]:
        grads = []
        for param in self._parameters:
            grads.append(None if param.grad is None else param.grad.clone())
        return grads

    def _set_grads(self, grads: list[torch.Tensor | None]) -> None:
        for param, grad in zip(self._parameters, grads):
            param.grad = grad

    def _project_conflicting(
        self, grads: list[list[torch.Tensor | None]]
    ) -> list[torch.Tensor | None]:
        num_tasks = len(grads)
        merged = copy.deepcopy(grads)

        for i in range(num_tasks):
            for j in range(num_tasks):
                if i == j:
                    continue
                dot = self._dot_product(merged[i], grads[j])
                if dot < 0:
                    merged[i] = self._subtract_projection(merged[i], grads[j])

        return self._average_grads(merged)

    @staticmethod
    def _dot_product(
        grad_a: list[torch.Tensor | None], grad_b: list[torch.Tensor | None]
    ) -> torch.Tensor:
        dot = torch.tensor(0.0)
        for g_a, g_b in zip(grad_a, grad_b):
            if g_a is not None and g_b is not None:
                dot = dot + torch.sum(g_a * g_b)
        return dot

    @staticmethod
    def _subtract_projection(
        grad_a: list[torch.Tensor | None], grad_b: list[torch.Tensor | None]
    ) -> list[torch.Tensor | None]:
        dot_ab = PCGrad._dot_product(grad_a, grad_b)
        dot_bb = PCGrad._dot_product(grad_b, grad_b)
        if dot_bb <= 0:
            return grad_a

        coeff = dot_ab / (dot_bb + 1e-8)
        projected = []
        for g_a, g_b in zip(grad_a, grad_b):
            if g_a is None:
                projected.append(None)
            elif g_b is None:
                projected.append(g_a)
            else:
                projected.append(g_a - coeff * g_b)
        return projected

    @staticmethod
    def _average_grads(
        grads: list[list[torch.Tensor | None]]
    ) -> list[torch.Tensor | None]:
        if not grads:
            return []

        avg = [None] * len(grads[0])
        for idx in range(len(grads[0])):
            valid = [g[idx] for g in grads if g[idx] is not None]
            if valid:
                avg[idx] = torch.stack(valid).mean(dim=0)
        return avg

    def pc_backward(self, objectives: list[torch.Tensor]) -> None:
        if len(objectives) == 1:
            objectives[0].backward()
            return

        task_grads = []
        for idx, objective in enumerate(objectives):
            self._optimizer.zero_grad(set_to_none=True)
            retain = idx < len(objectives) - 1
            objective.backward(retain_graph=retain)
            task_grads.append(self._collect_grads())

        projected = self._project_conflicting(task_grads)
        self._optimizer.zero_grad(set_to_none=True)
        self._set_grads(projected)

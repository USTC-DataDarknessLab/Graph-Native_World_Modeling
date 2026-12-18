from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _mlp(input_dim: int, hidden_dim: int, output_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, output_dim),
    )


class CausalActionTransition(nn.Module):

    def __init__(self, latent_dim: int, action_dim: int, history_length: int = 3) -> None:
        super().__init__()
        if history_length < 1:
            raise ValueError("history_length must be positive.")
        self.latent_dim = int(latent_dim)
        self.action_dim = int(action_dim)
        self.history_length = int(history_length)
        input_dim = self.latent_dim + self.action_dim
        self.temporal_conv = nn.Conv1d(input_dim, self.latent_dim, self.history_length)
        self.action_residual = nn.Linear(self.action_dim, self.latent_dim, bias=False)
        self.norm = nn.LayerNorm(self.latent_dim)
        self._history: list[torch.Tensor] = []

    def reset_history(self) -> None:
        self._history.clear()

    def _history_sequence(self, current: torch.Tensor) -> torch.Tensor:
        if self._history and self._history[-1].shape != current.shape:


            self.reset_history()
        sequence = [*self._history[-(self.history_length - 1) :], current]
        if len(sequence) < self.history_length:
            padding = [torch.zeros_like(current) for _ in range(self.history_length - len(sequence))]
            sequence = [*padding, *sequence]
        return torch.stack(sequence, dim=1)

    def forward(
        self,
        node_state: torch.Tensor,
        action_token: torch.Tensor,
        *,
        commit_history: bool = True,
    ) -> torch.Tensor:
        if node_state.ndim != 2 or node_state.shape[1] != self.latent_dim:
            raise ValueError("node_state must have shape [num_nodes, latent_dim].")
        if action_token.shape != (node_state.shape[0], self.action_dim):
            raise ValueError("action_token must have shape [num_nodes, action_dim].")
        current = torch.cat([node_state, action_token], dim=-1)
        sequence = self._history_sequence(current)
        convolution_input = sequence.transpose(1, 2)
        temporal = self.temporal_conv(convolution_input).squeeze(-1)
        predicted = self.norm(node_state + temporal + self.action_residual(action_token))
        if commit_history:
            self._history.append(current.detach())
            if len(self._history) > self.history_length - 1:
                self._history.pop(0)
        return predicted


class PairScorer(nn.Module):

    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        self.network = _mlp(2 * latent_dim, latent_dim, 1)

    def forward(self, node_state: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
        if pairs.ndim != 2 or pairs.shape[0] != 2:
            raise ValueError("pairs must have shape [2, number_of_pairs].")
        if pairs.numel() == 0:
            return node_state.new_empty((0,))
        source, destination = pairs.long()
        value = torch.cat(
            [node_state.index_select(0, source), node_state.index_select(0, destination)],
            dim=-1,
        )
        return self.network(value).squeeze(-1)


class SupervisedActionController(nn.Module):

    NODE_OPERATIONS = ("add_node", "remove_node", "modify_node")
    EDGE_OPERATIONS = ("add_edge", "remove_edge")

    def __init__(self, latent_dim: int, action_dim: int) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.action_dim = int(action_dim)
        self.node_logits = _mlp(latent_dim, latent_dim, len(self.NODE_OPERATIONS))

        self.edge_endpoint_logits = _mlp(latent_dim, latent_dim, 4)
        self.subgraph_logits = _mlp(latent_dim, latent_dim, 1)
        self.edge_add_scorer = PairScorer(latent_dim)
        self.edge_remove_scorer = PairScorer(latent_dim)
        self.node_operation_embedding = nn.Parameter(
            torch.empty(len(self.NODE_OPERATIONS), action_dim)
        )
        self.edge_operation_embedding = nn.Parameter(
            torch.empty(len(self.EDGE_OPERATIONS), action_dim)
        )
        self.subgraph_operation_embedding = nn.Parameter(torch.empty(action_dim))
        nn.init.xavier_uniform_(self.node_operation_embedding)
        nn.init.xavier_uniform_(self.edge_operation_embedding)
        nn.init.normal_(self.subgraph_operation_embedding, std=0.02)

    def node_action(self, node_state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.node_logits(node_state)
        probabilities = torch.sigmoid(logits)
        token = probabilities @ self.node_operation_embedding
        return logits, token

    def edge_action(self, node_state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.edge_endpoint_logits(node_state)
        probabilities = torch.sigmoid(logits).reshape(-1, 2, 2)


        operation_mass = probabilities.mean(dim=-1)
        token = operation_mass @ self.edge_operation_embedding
        return logits, token

    def subgraph_action(self, node_state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.subgraph_logits(node_state).squeeze(-1)
        token = torch.sigmoid(logits).unsqueeze(-1) * self.subgraph_operation_embedding
        return logits, token

    def edge_pair_logits(
        self, node_state: torch.Tensor, pairs: torch.Tensor, operation: str
    ) -> torch.Tensor:
        if operation == "add_edge":
            return self.edge_add_scorer(node_state, pairs)
        if operation == "remove_edge":
            return self.edge_remove_scorer(node_state, pairs)
        raise ValueError(f"Unknown edge action operation {operation!r}.")


class NodeTaskHeads(nn.Module):

    def __init__(self, latent_dim: int, property_dim: int) -> None:
        super().__init__()
        self.addition = _mlp(latent_dim, latent_dim, 1)
        self.removal = _mlp(latent_dim, latent_dim, 1)
        self.semantic = _mlp(latent_dim, latent_dim, 1)
        self.property = _mlp(latent_dim, latent_dim, property_dim)

    def forward(
        self,
        state: torch.Tensor,
        property_node_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:


        property_state = (
            state
            if property_node_ids is None
            else state.index_select(0, property_node_ids.long())
        )
        return {
            "addition": self.addition(state).squeeze(-1),
            "removal": self.removal(state).squeeze(-1),
            "semantic": self.semantic(property_state).squeeze(-1),
            "property_residual": self.property(property_state),
        }


class EdgeTaskHeads(nn.Module):

    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        self.addition = PairScorer(latent_dim)
        self.removal = PairScorer(latent_dim)
        self.count = _mlp(latent_dim, latent_dim, 2)

    def pair_logits(
        self, state: torch.Tensor, pairs: torch.Tensor, operation: str
    ) -> torch.Tensor:
        if operation == "add_edge":
            return self.addition(state, pairs)
        if operation == "remove_edge":
            return self.removal(state, pairs)
        raise ValueError(f"Unknown edge task operation {operation!r}.")

    def count_log1p(self, state: torch.Tensor) -> torch.Tensor:
        return F.softplus(self.count(state.mean(dim=0)))


class StructuralTaskHead(nn.Module):

    def __init__(self, latent_dim: int, descriptor_dim: int = 6) -> None:
        super().__init__()
        self.network = _mlp(latent_dim, latent_dim, descriptor_dim)

    def forward(self, centre_state: torch.Tensor) -> torch.Tensor:
        return self.network(centre_state)

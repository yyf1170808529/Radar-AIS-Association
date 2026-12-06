import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch_geometric.utils import softmax
from torch_geometric.utils import dense_to_sparse


def build_temporal_edge_index(num_nodes, seq_len):
    adj = torch.zeros((seq_len, seq_len))
    for t in range(seq_len - 1):
        adj[t, t + 1] = 1
    edge_index_single, _ = dense_to_sparse(adj)
    edge_indices = []
    for i in range(num_nodes):
        offset = i * seq_len
        edge_index_offset = edge_index_single + offset
        edge_indices.append(edge_index_offset)
    edge_index = torch.cat(edge_indices, dim=1)
    return edge_index
SUPPORTED_PAIR_FEATURES = {"dx", "dy", "distance", "distance2", "theta", "speed_diff"}


def parse_temporal_scales(temporal_scales):
    if temporal_scales is None:
        return None
    if isinstance(temporal_scales, str):
        temporal_scales = [item.strip() for item in temporal_scales.split(",") if item.strip()]
    scales = sorted({int(item) for item in temporal_scales})
    if not scales or any(scale <= 0 for scale in scales):
        raise ValueError("temporal_scales must contain positive integers.")
    return scales
def parse_pair_features(pair_features):
    if pair_features is None:
        return ["dx", "dy", "distance", "distance2"]
    if isinstance(pair_features, str):
        if pair_features.strip().lower() in {"", "none", "no", "null"}:
            return []
        pair_features = [item.strip() for item in pair_features.split(",") if item.strip()]
    pair_features = list(pair_features)
    unknown = [item for item in pair_features if item not in SUPPORTED_PAIR_FEATURES]
    if unknown:
        raise ValueError(
            f"Unsupported pair feature(s): {unknown}. "
            f"Use any of: {sorted(SUPPORTED_PAIR_FEATURES)}"
        )
    return pair_features
class TemporalAttention(nn.Module):

    def __init__(self, hidden_dim, num_heads=4):
        super().__init__()
        self.temporal_attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, batch_first=True)

    def forward(self, x):
        attn_out, _ = self.temporal_attn(x, x, x)
        x = x + attn_out
        return x.mean(dim=1)
class SpatialAttention(nn.Module):

    def __init__(self, hidden_dim, num_heads=4):
        super().__init__()
        self.spatial_attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, batch_first=True)

    def forward(self, feat_A, feat_B):
        Q = feat_A.unsqueeze(1)
        K = feat_B.unsqueeze(0).expand(feat_A.size(0), feat_B.size(0), feat_B.size(1))
        V = K
        attn_out, _ =  self.spatial_attn(Q, K, V)
        attn_out = attn_out.squeeze(1) + feat_A
        return attn_out
class FeedForwardNetwork(nn.Module):

    def __init__(self, input_dim, hidden_dim, ffn_dim=None):
        super().__init__()
        ffn_dim = ffn_dim or hidden_dim * 2
        self.ffn = nn.Sequential(
            nn.Linear(input_dim, ffn_dim),
            nn.ReLU(),
            nn.Linear(ffn_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )

    def forward(self, x):
        return self.ffn(x)
class UncertaintySimilarity(nn.Module):

    def __init__(self, hidden_dim, input_dim, epsilon=1e-6, temperature=1.0):
        super().__init__()
        self.feature_transform = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU()
        )
        self.mean_head = nn.Linear(hidden_dim, 1)
        nn.init.xavier_uniform_(self.mean_head.weight, gain=0.01)
        nn.init.zeros_(self.mean_head.bias)
        self.var_head = nn.Linear(hidden_dim, 1)
        nn.init.xavier_uniform_(self.var_head.weight, gain=0.01)
        nn.init.constant_(self.var_head.bias, -5.0)
        self.epsilon = epsilon
        self.temperature = temperature

    def forward(self, paired_features):
        features = self.feature_transform(paired_features)
        mean_logits = self.mean_head(features)
        mean = torch.sigmoid(mean_logits)
        log_variance = torch.clamp(self.var_head(features), min=-10.0, max=10.0)
        variance = torch.exp(log_variance) + self.epsilon
        uncertainty = torch.sqrt(variance)
        confidence = torch.exp(-uncertainty * self.temperature)
        similarity = mean * confidence
        return {
            "similarity": similarity,
            "logits": mean_logits,
            "mean": mean,
            "variance": variance,
            "uncertainty": uncertainty,
            "confidence": confidence,
        }
class TrajectoryMatchingNet(nn.Module):

    def __init__(
        self,
        input_dim,
        hidden_dim=128,
        gat_heads=4,
        uncertainty_temperature=1.25,
        pair_features=None,
        use_embedding_features=True,
        temporal_scales=None,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self._edge_index_cache = {}
        self.pair_features = parse_pair_features(pair_features)
        self.pair_extra_dim = len(self.pair_features)
        self.use_embedding_features = use_embedding_features
        self.temporal_scales = parse_temporal_scales(temporal_scales)
        self.sinkhorn_geometry_logit = nn.Parameter(torch.tensor(-10.0))
        self.similarity_input_dim = (
            (hidden_dim * 2 if self.use_embedding_features else 0) + self.pair_extra_dim
        )
        if self.similarity_input_dim <= 0:
            raise ValueError("At least one of h_A/h_R or pair_features must be enabled.")
        self.feature_input_A = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU())
        self.feature_input_V = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU())
        self.gat_A = GATConv(hidden_dim, hidden_dim, heads=gat_heads, concat=False)
        self.gat_V = GATConv(hidden_dim, hidden_dim, heads=gat_heads, concat=False)
        self.temporal_attention_A = TemporalAttention(hidden_dim)
        self.temporal_attention_V = TemporalAttention(hidden_dim)
        self.scale_attention_A = nn.Linear(hidden_dim, 1)
        self.scale_attention_V = nn.Linear(hidden_dim, 1)
        self.spatial_attention_A = SpatialAttention(hidden_dim=hidden_dim)
        self.spatial_attention_V = SpatialAttention(hidden_dim=hidden_dim)
        self.ffn_A = FeedForwardNetwork(hidden_dim * 2, hidden_dim)
        self.ffn_V = FeedForwardNetwork(hidden_dim * 2, hidden_dim)
        self.similarity = UncertaintySimilarity(
            hidden_dim,
            input_dim=self.similarity_input_dim,
            temperature=uncertainty_temperature
        )

    def set_learned_sinkhorn_geometry_weight(self, initial_weight):
        initial_weight = max(float(initial_weight), 1e-6)
        initial = torch.tensor(
            initial_weight,
            dtype=self.sinkhorn_geometry_logit.dtype,
            device=self.sinkhorn_geometry_logit.device,
        )
        with torch.no_grad():
            self.sinkhorn_geometry_logit.copy_(torch.log(torch.expm1(initial)))

    def learned_sinkhorn_geometry_weight(self):
        return F.softplus(self.sinkhorn_geometry_logit)

    def _get_temporal_edge_index(self, num_nodes, scale, device):
        cache_key = (num_nodes, scale, str(device))
        edge_index = self._edge_index_cache.get(cache_key)
        if edge_index is None:
            edge_index = build_temporal_edge_index(num_nodes, scale).to(device)
            self._edge_index_cache[cache_key] = edge_index
        return edge_index

    def _encode_temporal(self, traj, feature_input, gat_layer, temporal_attention, scale_attention):
        num_nodes, seq_len, _ = traj.shape
        scales = self.temporal_scales or [seq_len]
        if max(scales) > seq_len:
            raise ValueError(f"temporal_scales {scales} cannot exceed input sequence length {seq_len}.")
        scale_features = []
        for scale in scales:
            traj_scale = traj[:, -scale:, :]
            feat = feature_input(traj_scale)
            edge_index = self._get_temporal_edge_index(num_nodes, scale, traj.device)
            feat_gnn = gat_layer(
                feat.reshape(num_nodes * scale, self.hidden_dim),
                edge_index,
            ).reshape(num_nodes, scale, self.hidden_dim)
            scale_features.append(temporal_attention(feat_gnn + feat))
        if len(scale_features) == 1:
            return scale_features[0]
        stacked_features = torch.stack(scale_features, dim=1)
        weights = torch.softmax(scale_attention(stacked_features), dim=1)
        return (stacked_features * weights).sum(dim=1)
    @staticmethod

    def _last_speed(traj):
        if traj.size(-1) >= 3:
            return traj[:, -1, 2:3]
        if traj.size(1) >= 2:
            return torch.norm(traj[:, -1, :2] - traj[:, -2, :2], dim=-1, keepdim=True)
        return torch.zeros(traj.size(0), 1, device=traj.device, dtype=traj.dtype)

    def _build_pair_extra_features(self, traj_A, traj_B):
        pos_A = traj_A[:, -1, :2]
        pos_B = traj_B[:, -1, :2]
        delta_xy = pos_A.unsqueeze(1) - pos_B.unsqueeze(0)
        pair_features = []
        if "dx" in self.pair_features:
            pair_features.append(delta_xy[..., 0:1])
        if "dy" in self.pair_features:
            pair_features.append(delta_xy[..., 1:2])
        if "distance" in self.pair_features or "distance2" in self.pair_features:
            distance = torch.norm(delta_xy, dim=-1, keepdim=True)
            distance = distance / distance.detach().mean().clamp_min(1e-6)
            if "distance" in self.pair_features:
                pair_features.append(distance)
            if "distance2" in self.pair_features:
                pair_features.append(distance.square())
        if "theta" in self.pair_features:
            theta = torch.atan2(delta_xy[..., 1:2], delta_xy[..., 0:1]) / torch.pi
            pair_features.append(theta)
        if "speed_diff" in self.pair_features:
            speed_A = self._last_speed(traj_A)
            speed_B = self._last_speed(traj_B)
            speed_diff = torch.abs(speed_A.unsqueeze(1) - speed_B.unsqueeze(0))
            speed_diff = speed_diff / speed_diff.detach().mean().clamp_min(1e-6)
            pair_features.append(speed_diff)
        if not pair_features:
            return delta_xy.new_zeros(delta_xy.size(0), delta_xy.size(1), 0)
        return torch.cat(pair_features, dim=-1)

    def _spatial_attention_batch(self, spatial_layer, query_features, context_features):
        batch_size, num_query, hidden_dim = query_features.shape
        num_context = context_features.size(1)
        query = query_features.reshape(batch_size * num_query, 1, hidden_dim)
        key_value = (
            context_features.unsqueeze(1)
            .expand(batch_size, num_query, num_context, hidden_dim)
            .reshape(batch_size * num_query, num_context, hidden_dim)
        )
        attn_out, _ = spatial_layer.spatial_attn(query, key_value, key_value)
        return attn_out.squeeze(1).reshape(batch_size, num_query, hidden_dim) + query_features

    def _build_pair_extra_features_batch(self, traj_A, traj_B):
        pos_A = traj_A[:, :, -1, :2]
        pos_B = traj_B[:, :, -1, :2]
        delta_xy = pos_A.unsqueeze(2) - pos_B.unsqueeze(1)
        pair_features = []
        if "dx" in self.pair_features:
            pair_features.append(delta_xy[..., 0:1])
        if "dy" in self.pair_features:
            pair_features.append(delta_xy[..., 1:2])
        if "distance" in self.pair_features or "distance2" in self.pair_features:
            distance = torch.norm(delta_xy, dim=-1, keepdim=True)
            distance_mean = distance.detach().mean(dim=(1, 2), keepdim=True).clamp_min(1e-6)
            distance = distance / distance_mean
            if "distance" in self.pair_features:
                pair_features.append(distance)
            if "distance2" in self.pair_features:
                pair_features.append(distance.square())
        if "theta" in self.pair_features:
            theta = torch.atan2(delta_xy[..., 1:2], delta_xy[..., 0:1]) / torch.pi
            pair_features.append(theta)
        if "speed_diff" in self.pair_features:
            speed_A = self._last_speed(traj_A.reshape(-1, traj_A.size(2), traj_A.size(3))).reshape(
                traj_A.size(0), traj_A.size(1), 1
            )
            speed_B = self._last_speed(traj_B.reshape(-1, traj_B.size(2), traj_B.size(3))).reshape(
                traj_B.size(0), traj_B.size(1), 1
            )
            speed_diff = torch.abs(speed_A.unsqueeze(2) - speed_B.unsqueeze(1))
            speed_mean = speed_diff.detach().mean(dim=(1, 2), keepdim=True).clamp_min(1e-6)
            pair_features.append(speed_diff / speed_mean)
        if not pair_features:
            return delta_xy.new_zeros(delta_xy.size(0), delta_xy.size(1), delta_xy.size(2), 0)
        return torch.cat(pair_features, dim=-1)

    def forward_batch_same_shape(self, traj_A, traj_B, return_uncertainty=False):
        batch_size, num_A, seq_len, input_dim = traj_A.shape
        _, num_B, _, _ = traj_B.shape
        flat_A = traj_A.reshape(batch_size * num_A, seq_len, input_dim)
        flat_B = traj_B.reshape(batch_size * num_B, seq_len, input_dim)
        feat_A_temporal = self._encode_temporal(
            flat_A,
            self.feature_input_A,
            self.gat_A,
            self.temporal_attention_A,
            self.scale_attention_A,
        ).reshape(batch_size, num_A, self.hidden_dim)
        feat_B_temporal = self._encode_temporal(
            flat_B,
            self.feature_input_V,
            self.gat_V,
            self.temporal_attention_V,
            self.scale_attention_V,
        ).reshape(batch_size, num_B, self.hidden_dim)
        feat_A_spatial = self._spatial_attention_batch(
            self.spatial_attention_A,
            feat_A_temporal,
            feat_A_temporal,
        )
        feat_B_spatial = self._spatial_attention_batch(
            self.spatial_attention_V,
            feat_B_temporal,
            feat_B_temporal,
        )
        feat_A_concat = torch.cat([feat_A_temporal, feat_A_spatial], dim=-1)
        feat_B_concat = torch.cat([feat_B_temporal, feat_B_spatial], dim=-1)
        feat_A_final = (
            self.ffn_A(feat_A_concat.reshape(batch_size * num_A, -1)).reshape(batch_size, num_A, self.hidden_dim)
            + feat_A_temporal
            + feat_A_spatial
        )
        feat_B_final = (
            self.ffn_V(feat_B_concat.reshape(batch_size * num_B, -1)).reshape(batch_size, num_B, self.hidden_dim)
            + feat_B_temporal
            + feat_B_spatial
        )
        paired_parts = []
        if self.use_embedding_features:
            feat_A_expanded = feat_A_final.unsqueeze(2).expand(batch_size, num_A, num_B, -1)
            feat_B_expanded = feat_B_final.unsqueeze(1).expand(batch_size, num_A, num_B, -1)
            paired_parts.extend([feat_A_expanded, feat_B_expanded])
        pair_extra = self._build_pair_extra_features_batch(traj_A, traj_B)
        if self.pair_extra_dim > 0:
            paired_parts.append(pair_extra)
        paired_features = torch.cat(paired_parts, dim=-1)
        similarity_output = self.similarity(paired_features.reshape(-1, self.similarity_input_dim))
        similarity_matrix = similarity_output["similarity"].reshape(batch_size, num_A, num_B)
        if return_uncertainty:
            return {
                "similarity": similarity_matrix,
                "logits": similarity_output["logits"].reshape(batch_size, num_A, num_B),
                "mean": similarity_output["mean"].reshape(batch_size, num_A, num_B),
                "uncertainty": similarity_output["uncertainty"].reshape(batch_size, num_A, num_B),
                "confidence": similarity_output["confidence"].reshape(batch_size, num_A, num_B),
                "embedding_A": feat_A_final,
                "embedding_B": feat_B_final,
            }
        return similarity_matrix

    def forward(self, traj_A, traj_B, return_uncertainty=False):
        N_A, seq_len, _ = traj_A.shape
        N_B, _, _ = traj_B.shape
        feat_A_temporal = self._encode_temporal(
            traj_A,
            self.feature_input_A,
            self.gat_A,
            self.temporal_attention_A,
            self.scale_attention_A,
        )
        feat_B_temporal = self._encode_temporal(
            traj_B,
            self.feature_input_V,
            self.gat_V,
            self.temporal_attention_V,
            self.scale_attention_V,
        )
        feat_A_spatial = self.spatial_attention_A(feat_A_temporal, feat_A_temporal)
        feat_B_spatial = self.spatial_attention_V(feat_B_temporal, feat_B_temporal)
        feat_A_concat = torch.cat([feat_A_temporal, feat_A_spatial], dim=-1)
        feat_B_concat = torch.cat([feat_B_temporal, feat_B_spatial], dim=-1)
        feat_A_final = self.ffn_A(feat_A_concat) + feat_A_temporal + feat_A_spatial
        feat_B_final = self.ffn_V(feat_B_concat) + feat_B_temporal + feat_B_spatial
        paired_parts = []
        if self.use_embedding_features:
            feat_A_expanded = feat_A_final.unsqueeze(1).expand(N_A, N_B, -1)
            feat_B_expanded = feat_B_final.unsqueeze(0).expand(N_A, N_B, -1)
            paired_parts.extend([feat_A_expanded, feat_B_expanded])
        pair_extra = self._build_pair_extra_features(traj_A, traj_B)
        if self.pair_extra_dim > 0:
            paired_parts.append(pair_extra)
        paired_features = torch.cat(paired_parts, dim=2)
        similarity_output = self.similarity(
            paired_features.view(-1, self.similarity_input_dim)
        )
        similarity_matrix = similarity_output['similarity'].view(N_A, N_B)
        if return_uncertainty:
            uncertainty_matrix = similarity_output['uncertainty'].view(N_A, N_B)
            confidence_matrix = similarity_output['confidence'].view(N_A, N_B)
            mean_matrix = similarity_output['mean'].view(N_A, N_B)
            logits_matrix = similarity_output['logits'].view(N_A, N_B)
            return {
                'similarity': similarity_matrix,
                'logits': logits_matrix,
                'mean': mean_matrix,
                'uncertainty': uncertainty_matrix,
                'confidence': confidence_matrix,
                'embedding_A': feat_A_final,
                'embedding_B': feat_B_final
            }
        else:
            return similarity_matrix

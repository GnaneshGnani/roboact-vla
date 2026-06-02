import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.net(x)


class RoboActPolicy(nn.Module):
    def __init__(self, config):
        super().__init__()
        data_config = config["data"]
        model_config = config["model"]
        feature_dim = int(model_config["feature_dim"])
        hidden_dim = int(model_config["hidden_dim"])
        dropout = float(model_config["dropout"])
        self.use_images = bool(model_config.get("use_images", True))
        self.use_state = bool(model_config.get("use_state", True))
        self.use_text = bool(model_config.get("use_text", True))
        self.frames_per_sample = int(model_config["frames_per_sample"])
        self.num_cameras = len(data_config["image_keys"]) if self.use_images else 0
        self.action_dim = int(model_config["action_dim"])
        self.use_gripper_bce = bool(model_config.get("use_gripper_bce", True))

        self.image_proj = MLP(feature_dim, hidden_dim, hidden_dim, dropout)
        self.text_proj = MLP(feature_dim, hidden_dim, hidden_dim, dropout)
        self.state_proj = MLP(int(model_config["state_dim"]), hidden_dim, hidden_dim, dropout)

        max_tokens = self.num_cameras * self.frames_per_sample
        max_tokens += 1 if self.use_text else 0
        max_tokens += 1 if self.use_state else 0
        if max_tokens <= 0:
            raise ValueError("At least one of use_images, use_state, or use_text must be enabled.")

        self.position = nn.Parameter(torch.zeros(1, max_tokens, hidden_dim))
        self.modality = nn.Parameter(torch.zeros(3, hidden_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model = hidden_dim,
            nhead = int(model_config["n_head"]),
            dim_feedforward = 4 * hidden_dim,
            dropout = dropout,
            activation = "gelu",
            batch_first = True,
            norm_first = True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers = int(model_config["n_layer"]),
            enable_nested_tensor = False,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.action_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.action_dim),
        )

        nn.init.normal_(self.position, mean = 0.0, std = 0.02)
        nn.init.normal_(self.modality, mean = 0.0, std = 0.02)

    def forward(self, video_features, state, text_feature):
        tokens = []
        if self.use_text:
            text_token = self.text_proj(text_feature).unsqueeze(1)
            text_token = text_token + self.modality[0].view(1, 1, -1)
            tokens.append(text_token)
        if self.use_state:
            state_token = self.state_proj(state).unsqueeze(1)
            state_token = state_token + self.modality[1].view(1, 1, -1)
            tokens.append(state_token)
        if self.use_images:
            batch_size = video_features.shape[0]
            image_tokens = video_features.reshape(batch_size, -1, video_features.shape[-1])
            image_tokens = self.image_proj(image_tokens)
            image_tokens = image_tokens + self.modality[2].view(1, 1, -1)
            tokens.append(image_tokens)

        sequence = torch.cat(tokens, dim = 1)
        sequence = sequence + self.position[:, :sequence.shape[1], :]
        encoded = self.encoder(sequence)
        pooled = self.norm(encoded.mean(dim = 1))
        return self.action_head(pooled)


def decode_action_prediction(prediction, use_gripper_bce):
    if not use_gripper_bce:
        return prediction
    continuous = prediction[:, :-1]
    gripper = torch.sigmoid(prediction[:, -1:]).round()
    return torch.cat([continuous, gripper], dim = -1)


def action_loss(prediction, target, use_gripper_bce, gripper_loss_weight):
    if use_gripper_bce:
        continuous_loss = F.smooth_l1_loss(prediction[:, :-1], target[:, :-1])
        gripper_target = (target[:, -1] > 0.5).float()
        gripper_loss = F.binary_cross_entropy_with_logits(prediction[:, -1], gripper_target)
        return continuous_loss + float(gripper_loss_weight) * gripper_loss
    return F.smooth_l1_loss(prediction, target)


def action_metrics(prediction, target, use_gripper_bce):
    if use_gripper_bce:
        continuous_prediction = prediction[:, :-1]
        continuous_target = target[:, :-1]
        gripper_prob = torch.sigmoid(prediction[:, -1])
        gripper_prediction = (gripper_prob > 0.5).float()
        gripper_target = (target[:, -1] > 0.5).float()
        decoded = torch.cat([continuous_prediction, gripper_prediction.unsqueeze(-1)], dim = -1)
        gripper_accuracy = (gripper_prediction == gripper_target).float().mean()
        gripper_bce = F.binary_cross_entropy_with_logits(prediction[:, -1], gripper_target)
    else:
        continuous_prediction = prediction[:, :-1]
        continuous_target = target[:, :-1]
        decoded = prediction
        gripper_accuracy = torch.tensor(0.0, device = prediction.device)
        gripper_bce = torch.tensor(0.0, device = prediction.device)

    return {
        "action_l1": torch.mean(torch.abs(decoded - target)),
        "continuous_l1": torch.mean(torch.abs(continuous_prediction - continuous_target)),
        "continuous_mse": F.mse_loss(continuous_prediction, continuous_target),
        "gripper_accuracy": gripper_accuracy,
        "gripper_bce": gripper_bce,
    }

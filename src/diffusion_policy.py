import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model import MLP


def sinusoidal_embedding(timestep, dim):
    half_dim = dim // 2
    scale = math.log(10000.0) / float(max(1, half_dim - 1))
    frequencies = torch.exp(
        torch.arange(half_dim, device = timestep.device, dtype = torch.float32) * -scale
    )
    values = timestep.float().unsqueeze(1) * frequencies.unsqueeze(0)
    embedding = torch.cat([torch.sin(values), torch.cos(values)], dim = 1)
    if dim % 2 == 1:
        embedding = F.pad(embedding, (0, 1))
    return embedding


class ObservationEncoder(nn.Module):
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
        return self.norm(encoded.mean(dim = 1))


class DiffusionPolicy(nn.Module):
    def __init__(self, config):
        super().__init__()
        model_config = config["model"]
        hidden_dim = int(model_config["hidden_dim"])
        dropout = float(model_config["dropout"])
        self.action_dim = int(model_config["action_dim"])
        self.action_horizon = int(model_config.get("action_horizon", 4))
        self.observation_encoder = ObservationEncoder(config)
        self.action_proj = nn.Linear(self.action_dim, hidden_dim)
        self.time_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.condition_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.action_position = nn.Parameter(torch.zeros(1, self.action_horizon, hidden_dim))
        decoder_layer = nn.TransformerEncoderLayer(
            d_model = hidden_dim,
            nhead = int(model_config["n_head"]),
            dim_feedforward = 4 * hidden_dim,
            dropout = dropout,
            activation = "gelu",
            batch_first = True,
            norm_first = True,
        )
        self.decoder = nn.TransformerEncoder(
            decoder_layer,
            num_layers = int(model_config.get("diffusion_n_layer", model_config["n_layer"])),
            enable_nested_tensor = False,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.noise_head = nn.Linear(hidden_dim, self.action_dim)

        nn.init.normal_(self.action_position, mean = 0.0, std = 0.02)

    def forward(self, noisy_action, timestep, video_features, state, text_feature):
        condition = self.observation_encoder(video_features, state, text_feature)
        time_embedding = sinusoidal_embedding(timestep, condition.shape[-1]).to(condition.dtype)
        time_embedding = self.time_proj(time_embedding)
        condition = self.condition_proj(condition)
        action_tokens = self.action_proj(noisy_action)
        action_tokens = action_tokens + self.action_position[:, :action_tokens.shape[1], :]
        action_tokens = action_tokens + condition.unsqueeze(1) + time_embedding.unsqueeze(1)
        decoded = self.decoder(action_tokens)
        decoded = self.norm(decoded)
        return self.noise_head(decoded)


class ActionDiffusionScheduler(nn.Module):
    def __init__(self, num_train_timesteps = 64, beta_start = 0.0001, beta_end = 0.02):
        super().__init__()
        betas = torch.linspace(float(beta_start), float(beta_end), int(num_train_timesteps), dtype = torch.float32)
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim = 0)
        self.num_train_timesteps = int(num_train_timesteps)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)
        self.register_buffer("sqrt_alphas", torch.sqrt(alphas))
        self.register_buffer("sqrt_alpha_bars", torch.sqrt(alpha_bars))
        self.register_buffer("sqrt_one_minus_alpha_bars", torch.sqrt(1.0 - alpha_bars))

    def add_noise(self, clean_action, noise, timestep):
        shape = (clean_action.shape[0],) + (1,) * (clean_action.ndim - 1)
        sqrt_alpha_bar = self.sqrt_alpha_bars[timestep].view(shape).to(clean_action.dtype)
        sqrt_one_minus = self.sqrt_one_minus_alpha_bars[timestep].view(shape).to(clean_action.dtype)
        return sqrt_alpha_bar * clean_action + sqrt_one_minus * noise

    def ddim_timesteps(self, num_inference_steps, device):
        steps = int(num_inference_steps)
        steps = max(1, min(steps, self.num_train_timesteps))
        values = torch.linspace(self.num_train_timesteps - 1, 0, steps, device = device)
        return values.round().long().unique_consecutive()


def diffusion_loss(model, scheduler, batch, device):
    action_chunk = batch["action_chunk"]
    timestep = torch.randint(
        low = 0,
        high = scheduler.num_train_timesteps,
        size = (action_chunk.shape[0],),
        device = device,
    )
    noise = torch.randn_like(action_chunk)
    noisy_action = scheduler.add_noise(action_chunk, noise, timestep)
    prediction = model(
        noisy_action,
        timestep,
        batch["video_features"],
        batch["state"],
        batch["text_feature"],
    )
    return F.mse_loss(prediction, noise)


@torch.no_grad()
def sample_action_chunks(model, scheduler, batch, num_inference_steps, clip_sample):
    device = batch["action_chunk"].device
    action = torch.randn_like(batch["action_chunk"])
    timesteps = scheduler.ddim_timesteps(num_inference_steps, device)
    for index, timestep_value in enumerate(timesteps):
        timestep = torch.full((action.shape[0],), int(timestep_value.item()), device = device, dtype = torch.long)
        prediction = model(
            action,
            timestep,
            batch["video_features"],
            batch["state"],
            batch["text_feature"],
        )
        alpha_bar = scheduler.alpha_bars[timestep].view(-1, 1, 1).to(action.dtype)
        sqrt_alpha_bar = torch.sqrt(alpha_bar)
        sqrt_one_minus = torch.sqrt(1.0 - alpha_bar)
        clean = (action - sqrt_one_minus * prediction) / torch.clamp(sqrt_alpha_bar, min = 1e-6)
        if bool(clip_sample):
            clean = clean.clamp(-1.0, 1.0)
        if index == len(timesteps) - 1:
            action = clean
        else:
            next_timestep = timesteps[index + 1]
            next_alpha_bar = scheduler.alpha_bars[next_timestep].view(1, 1, 1).to(action.dtype)
            action = torch.sqrt(next_alpha_bar) * clean
            action = action + torch.sqrt(1.0 - next_alpha_bar) * prediction
    return action


def first_action_metrics(prediction_chunk, target_chunk):
    prediction = prediction_chunk[:, 0, :]
    target = target_chunk[:, 0, :]
    gripper_prediction = (prediction[:, -1] > 0.5).float()
    gripper_target = (target[:, -1] > 0.5).float()
    decoded = torch.cat([prediction[:, :-1], gripper_prediction.unsqueeze(-1)], dim = -1)
    return {
        "action_l1": torch.mean(torch.abs(decoded - target)),
        "continuous_l1": torch.mean(torch.abs(prediction[:, :-1] - target[:, :-1])),
        "continuous_mse": F.mse_loss(prediction[:, :-1], target[:, :-1]),
        "gripper_accuracy": (gripper_prediction == gripper_target).float().mean(),
        "chunk_l1": torch.mean(torch.abs(prediction_chunk - target_chunk)),
    }


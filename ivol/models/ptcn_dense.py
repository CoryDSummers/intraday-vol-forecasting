"""ptcn_dense: patched causal TCN with dense (per-token) supervision. Cory's primary network (P1/P2).

The primary network of the locked test (PREREGISTRATION.md). Layout and docstrings drafted with Claude;
the implementation is Cory's.

What the model computes:
    minute_window (B, L, C), last minute = forecast origin t
      -> PatchStem: Conv1d(C -> H, kernel = stride = patch_size)          (B, H, T)   T = L // patch_size
      -> n_levels causal dilated TemporalBlocks (dilation 1, 2, 4, ...)   (B, H, T)
      -> last token features[..., -1]                                     (B, H)
      -> head(cat[last token, context]) = delta                           (B,)
    forecast = base_forecast + delta
    (base_forecast is the har_d_ce forecast; the forecast is log RV of the next 30 minutes.)

    Dense supervision (training only, forward_aux): every token p also predicts its own next-30-minute log RV,
    aux_p = features[:, :, p] . aux_w + aux_b. The training loop builds that loss from dense_targets().

Training: the shared loop exploration/BasicMRMamba3/mr_pipeline.py:train_mr, unchanged (training tricks apply
to all models or none). It calls forward_aux when hyperparameters['w_aux'] > 0, and forward for the
early-stopping and validation predictions.

Requirements (checked by tests/test_ptcn_dense.py):
    1. Causal: token p depends only on minutes up to the end of its own patch, so minutes after the origin
       never change the forecast.
    2. At init the forecast equals base_forecast exactly and aux is 0 (zero-init last head layer, aux_w, aux_b).
    3. forward_aux(...)[0] equals forward(...) (both go through _forecast()).
    4. ValueError if the window is not lookback_minutes long, or lookback_minutes % patch_size != 0.
    5. bf16 autocast on the body when autocast_dtype is given; the head runs in its own (float32) dtype.

Hyperparameters used here: hidden (H), kernel, dropout, head_hidden. The training loop also reads lr,
weight_decay, batch_size and w_aux. Settings: the stored ptcn_L390_hard_ce settings + w_aux = 1.0
(PREREGISTRATION.md; configs/hp/).

Based on:
    Bai, Kolter & Koltun (2018), "An Empirical Evaluation of Generic Convolutional and Recurrent Networks for
    Sequence Modeling" (the TCN block), and Locus Lab's "Sequence Modeling Benchmarks and Temporal Convolutional
    Networks" code:
        https://arxiv.org/abs/1803.01271
        https://github.com/locuslab/TCN
    The exploration ptcn_dense, which this must reproduce within seed noise:
        exploration/BasicAttnTCN/attn_tcn.py:36-70      CausalConv1d, TemporalBlock, levels_for
        exploration/BasicAttnTCN/attn_tcn.py:198-211    PatchStem
        exploration/BasicAttnTCN/attn_tcn.py:241-277    PatchedTCNForecaster (ptcn)
        exploration/BasicMRMamba3/mr_pipeline.py:56-77  PTCNAux (the dense head)
        exploration/BasicMRMamba3/mr_mamba3.py:339      dense_targets (what the aux head is trained on)
"""
from __future__ import annotations

import torch
import torch.nn as nn
from   torch.nn.utils.parametrizations import weight_norm
import torch.nn.functional as F

DEFAULT_INIT_STD = 0.01 # std of the normal init for CausalConv1d weights

# ------------------------------------------------------------------------------------------- building blocks
class CausalConv1d(nn.Module):
    """1-D convolution that only looks backward in time.

    The input is padded with (kernel_size - 1) * dilation zeros on the LEFT only, so output step t sees inputs
    t - (kernel_size - 1) * dilation ... t and the length is unchanged. Weights are weight-normalised.

    Args:
        channels_in: input channels.
        channels_out: output channels.
        kernel_size: kernel size.
        dilation: dilation (gap between kernel taps).
        init_std: standard deviation of the normal distribution the weights are initialised from.
    """

    def __init__(
        self, 
        channels_in: int, 
        channels_out: int, 
        kernel_size: int, 
        dilation: int, 
        init_std: float = DEFAULT_INIT_STD
    ):
        super().__init__()
        self.left_padding = (kernel_size - 1) * dilation
        conv      = nn.Conv1d(channels_in, channels_out, kernel_size, dilation=dilation)
        nn.init.normal_(conv.weight, 0, init_std)
        self.conv = weight_norm(conv)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies the causal convolution.

        Args:
            x: (B, channels_in, T) input.

        Returns:
            (B, channels_out, T) output.
        """
        return self.conv(F.pad(x, (self.left_padding, 0)))


class TemporalBlock(nn.Module):
    """One residual TCN block (Bai et al. 2018): two causal convs with ReLU + dropout, plus a shortcut.

    Output = relu(F(x) + shortcut(x)), where F is the two convs. The shortcut is a 1x1 conv when the channel
    counts differ (so x can be added to F(x)) and the identity when they match. A 1x1 conv mixes channels
    within one time step only, so it can't break causality.

    Args:
        channels_in: input channels.
        channels_out: output channels.
        kernel_size: kernel size of both convs.
        dilation: dilation of both convs.
        dropout_probability: dropout after each conv.
    """

    def __init__(
        self, 
        channels_in: int, 
        channels_out: int, 
        kernel_size: int, 
        dilation: int, 
        dropout_probability: float
    ):
        super().__init__()
        self.conv1    = CausalConv1d(channels_in, channels_out, kernel_size, dilation)
        self.conv2    = CausalConv1d(channels_out, channels_out, kernel_size, dilation)
        self.dropout  = nn.Dropout(dropout_probability)
        self.shortcut = nn.Conv1d(channels_in, channels_out, 1) if channels_in != channels_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies the block.

        Args:
            x: (B, channels_in, T) input.

        Returns:
            (B, channels_out, T) output.
        """
        hidden = self.dropout(F.relu(self.conv1(x)))
        hidden = self.dropout(F.relu(self.conv2(hidden)))
        return F.relu(hidden + self.shortcut(x))


def levels_for(n_tokens: int, kernel_size: int) -> int:
    """Fewest TemporalBlock levels (dilations 1, 2, 4, ...) whose receptive field covers n_tokens.

    Each block has two convs, so after num_levels levels the receptive field is
    1 + 2(kernel_size - 1)(2^num_levels - 1) tokens.

    Args:
        n_tokens: tokens the receptive field must cover (the window length in tokens).
        kernel_size: kernel size of the convs.

    Returns:
        The number of levels, at least 1.
    """
    num_levels = 1
    while 1 + 2 * (kernel_size - 1) * (2 ** num_levels - 1) < n_tokens:
        num_levels += 1
    return num_levels


class PatchStem(nn.Module):
    """Groups the minute window into tokens of patch_size minutes and projects them to hidden_size channels.

    Conv1d(num_variables -> hidden_size, kernel_size = stride = patch_size). Token n covers minutes
    [patch_size * n, patch_size * n + patch_size - 1], so the last token ends exactly at the origin.

    Args:
        num_variables: input channels C per minute.
        hidden_size: output channels H per token.
        patch_size: minutes per token.
    """

    def __init__(self, num_variables: int, hidden_size: int, patch_size: int = 5):
        super().__init__()
        self.patch_size = patch_size
        self.conv = nn.Conv1d(num_variables, hidden_size, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Patches and projects the window.

        Args:
            x: (B, L, C) minute window.

        Returns:
            (B, hidden_size, L // patch_size) tokens.

        Raises:
            ValueError: if L is not a multiple of patch_size.
        """
        if x.shape[1] % self.patch_size:
            raise ValueError(f"window length {x.shape[1]} is not a multiple of the patch size {self.patch_size}")
        return self.conv(x.transpose(1, 2))


# ------------------------------------------------------------------------------------------------- the model
class PTCNDense(nn.Module):
    """Patched causal TCN + zero-init residual head over har_d_ce + a per-token dense aux head.

    The pipeline (registry.build_model, mr_pipeline.train_mr / load_model, the tests) calls the constructor and
    the forward methods POSITIONALLY, so the parameter names are free to change but their ORDER is not:
        PTCNDense(num_variables, context_width, hyperparameters, lookback_minutes, autocast_dtype, patch_size)
        model(minute_window, context, base_forecast)
        model.forward_aux(minute_window, context, base_forecast)

    Attributes:
        lookback_minutes: window length L in minutes.
        autocast_dtype: the autocast dtype for the body, or None.
        n_tokens: tokens per window, L // patch_size.
        n_levels: number of TemporalBlocks (levels_for).
        patch_stem: the PatchStem.
        blocks: the TemporalBlocks, dilations 1, 2, 4, ...
        head: the forecast head; its last layer starts at zero.
        aux_w, aux_b: the dense aux head's weight (hidden,) and bias (); both start at zero.
    """

    def __init__(self, num_variables: int, context_width: int, hyperparameters: dict, lookback_minutes: int,
                 autocast_dtype: torch.dtype | None = None, patch_size: int = 5):
        """Builds the patch stem, the TCN, the forecast head and the aux head.

        Args:
            num_variables: input channels C per minute (the stock's and SPY's minute features).
            context_width: width of the context vector (HAR lags, SPY lags, calendar + earnings flags,
                time-of-day one-hot).
            hyperparameters: dict with the keys hidden, kernel, dropout and head_hidden. The key names are fixed:
                they come from the stored settings files (configs/hp/), shared with the exploration models.
            lookback_minutes: window length L in minutes (390).
            autocast_dtype: torch.bfloat16 to run the body under autocast on a GPU, or None for plain float32.
            patch_size: minutes per token (5).

        Raises:
            ValueError: if lookback_minutes is not a multiple of patch_size.
        """
        super().__init__()
        if lookback_minutes % patch_size:
            raise ValueError(f"lookback_minutes {lookback_minutes} is not a multiple of the patch size {patch_size}")
        hidden_size = hyperparameters['hidden']
        kernel_size = hyperparameters['kernel']
        self.lookback_minutes = lookback_minutes
        self.autocast_dtype   = autocast_dtype
        self.n_tokens         = lookback_minutes // patch_size

        self.patch_stem = PatchStem(
          num_variables=num_variables, 
          hidden_size=hidden_size, 
          patch_size=patch_size
        )
        self.n_levels         = levels_for(self.n_tokens, kernel_size)
        self.blocks           = nn.ModuleList(
            [TemporalBlock(
                hidden_size, 
                hidden_size, 
                kernel_size, 2 ** i, 
                hyperparameters["dropout"]
                ) for i in range(self.n_levels)
            ]
        )
        self.head = self._head(hidden_size + context_width, hyperparameters)
        self.aux_w = nn.Parameter(torch.zeros(hidden_size))
        self.aux_b = nn.Parameter(torch.zeros(()))

    @staticmethod
    def _head(input_size, hyperparameters):
        """Builds the forecast head: Linear -> GELU -> Dropout -> Linear(-> 1).

        The last layer's weight and bias start at zero, so the head outputs 0 and the forecast equals
        base_forecast at step 0: training starts from the HAR forecast and learns a correction.

        Args:
            input_size: input width, hidden + context_width.
            hyperparameters: reads head_hidden and dropout.

        Returns:
            The head, an nn.Sequential.
        """
        head = nn.Sequential(
            nn.Linear(input_size, hyperparameters["head_hidden"]), 
            nn.GELU(), 
            nn.Dropout(hyperparameters["dropout"]),
            nn.Linear(hyperparameters["head_hidden"], 1)
        )
        nn.init.zeros_(head[-1].weight)
        nn.init.zeros_(head[-1].bias)
        return head

    def encode(self, minute_window: torch.Tensor) -> torch.Tensor:
        """Runs the minute window through the patch stem and the TCN.

        Runs under autocast when self.autocast_dtype is set.

        Args:
            minute_window: (B, L, C) minute features; the last minute is the forecast origin.

        Returns:
            (B, hidden, n_tokens) features of the last TCN level, one column per 5-minute token.

        Raises:
            ValueError: if the window is not lookback_minutes long.
        """
        if minute_window.shape[1] != self.lookback_minutes:
            raise ValueError(f"window has {minute_window.shape[1]} minutes, the model was built for {self.lookback_minutes}")
        with torch.autocast(device_type=minute_window.device.type, dtype=self.autocast_dtype or torch.float32, enabled=self.autocast_dtype is not None):
            hidden = self.patch_stem(minute_window)
            for block in self.blocks:
                hidden = block(hidden)
        return hidden

    def _forecast(self, features: torch.Tensor, context: torch.Tensor, base_forecast: torch.Tensor) -> torch.Tensor:
        """Turns encoded features into the forecast: base_forecast + head(cat[last token, context]).

        The body may have run under bf16 autocast, so the last token is cast to the head's own dtype (float32)
        first. forward() and forward_aux() both use this method, so their forecasts are identical by construction.

        Args:
            features: (B, hidden, n_tokens) output of encode().
            context: (B, context_width) context features.
            base_forecast: (B,) the har_d_ce forecast the network corrects.

        Returns:
            (B,) the forecast.
        """
        last_token = features[..., -1].to(self.head[0].weight.dtype)
        delta      = self.head(torch.cat([last_token, context], dim=-1)).squeeze(-1)
        return base_forecast + delta

    def forward(self, minute_window: torch.Tensor, context: torch.Tensor,
                base_forecast: torch.Tensor) -> torch.Tensor:
        """Forecasts next-30-minute log RV as base_forecast + head(cat[last token, context]).

        Args:
            minute_window: (B, L, C) minute features; the last minute is the forecast origin.
            context: (B, context_width) context features.
            base_forecast: (B,) the har_d_ce forecast the network corrects.

        Returns:
            (B,) the forecast.
        """
        return self._forecast(self.encode(minute_window), context, base_forecast)

    def forward_aux(self, minute_window: torch.Tensor, context: torch.Tensor,
                    base_forecast: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Training-time pass: the forecast plus every token's dense aux prediction.

        Encodes once and uses the features for both outputs; the forecast comes from _forecast(), as in forward().

        Args:
            minute_window: (B, L, C) minute features; the last minute is the forecast origin.
            context: (B, context_width) context features.
            base_forecast: (B,) the har_d_ce forecast the network corrects.

        Returns:
            A tuple (forecast, aux):
                forecast: (B,), identical to forward()'s.
                aux: (B, n_tokens), aux_p = features of token p · aux_w + aux_b.
        """
        features = self.encode(minute_window)
        forecast = self._forecast(features, context, base_forecast)
        aux      = features.transpose(1, 2).to(self.aux_w.dtype) @ self.aux_w + self.aux_b
        return forecast, aux
    

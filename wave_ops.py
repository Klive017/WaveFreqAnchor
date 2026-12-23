"""Wavelet and wave-propagation operators used by WaveFreqAnchor."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiLevelHaarDWT(nn.Module):
    """Multi-level Haar decomposition and exact inverse reconstruction."""

    def __init__(self, J=3):
        super().__init__()
        self.J = J
        kernel = torch.tensor(
            [
                [1.0, 1.0],
                [1.0, 1.0],
                [-1.0, -1.0],
                [1.0, 1.0],
                [1.0, -1.0],
                [1.0, -1.0],
                [-1.0, 1.0],
                [1.0, -1.0],
            ]
        ) / 2.0
        self.register_buffer(
            "filters", kernel.view(4, 1, 2, 2).repeat(3, 1, 1, 1)
        )

    def inverse(self, ll, highs):
        output = ll
        for level in range(self.J - 1, -1, -1):
            high = highs[level]
            lh, hl, hh = high.chunk(3, dim=1)
            batch, _, height, width = output.shape
            subbands = torch.empty(batch, 12, height, width, device=output.device)
            subbands[:, 0::4, :, :] = output
            subbands[:, 1::4, :, :] = lh
            subbands[:, 2::4, :, :] = hl
            subbands[:, 3::4, :, :] = hh
            output = F.conv_transpose2d(
                subbands, self.filters, stride=2, groups=3
            )
        return output

    def forward(self, x):
        highs = []
        ll = x
        for _ in range(self.J):
            subbands = F.conv2d(ll, self.filters, stride=2, groups=3)
            ll = subbands[:, 0::4, :, :]
            lh = subbands[:, 1::4, :, :]
            hl = subbands[:, 2::4, :, :]
            hh = subbands[:, 3::4, :, :]
            highs.append(torch.cat([lh, hl, hh], dim=1))
        return ll, highs


class AnisotropicWavePropagation(nn.Module):
    """Laplacian-initialized anisotropic damped wave propagation."""

    def __init__(self, dim, H=256, W=256, v_x=2.0, v_y=1.0):
        super().__init__()
        self.dim = dim
        self.H = H
        self.W = W

        self.register_buffer("v_x", torch.tensor(v_x))
        self.register_buffer("v_y", torch.tensor(v_y))

        # Fixed wave propagation parameters.
        self.alpha = nn.Parameter(torch.tensor(0.1))
        self.t = nn.Parameter(torch.tensor(1.0))

        freq_y = torch.fft.fftfreq(H) * 2 * math.pi
        freq_x = torch.fft.rfftfreq(W) * 2 * math.pi
        grid_y, grid_x = torch.meshgrid(freq_y, freq_x, indexing="ij")
        self.register_buffer("grid_y", grid_y.unsqueeze(0).unsqueeze(0))
        self.register_buffer("grid_x", grid_x.unsqueeze(0).unsqueeze(0))

        laplacian_kernel = torch.tensor(
            [[1.0, 1.0, 1.0], [1.0, -8.0, 1.0], [1.0, 1.0, 1.0]]
        ).view(1, 1, 3, 3) / 3.0
        self.register_buffer(
            "laplacian_filter", laplacian_kernel.repeat(dim, 1, 1, 1)
        )

    def extract_initial_velocity(self, x):
        return F.conv2d(
            x, self.laplacian_filter, padding=1, groups=self.dim
        )

    def forward(self, x):
        # FFT-based propagation is evaluated in FP32 for numerical stability.
        with torch.amp.autocast("cuda", enabled=False):
            initial_state = x.float()
            initial_velocity = self.extract_initial_velocity(initial_state)

            state_spectrum = torch.fft.rfft2(initial_state, norm="ortho")
            velocity_spectrum = torch.fft.rfft2(
                initial_velocity, norm="ortho"
            )

            v_x = self.v_x.float()
            v_y = self.v_y.float()
            alpha = self.alpha.float()
            propagation_time = self.t.float()

            angular_frequency_sq = (
                (v_y**2) * (self.grid_y.float() ** 2)
                + (v_x**2) * (self.grid_x.float() ** 2)
            )
            damping_sq = (alpha / 2) ** 2
            damped_frequency = torch.sqrt(
                torch.clamp(angular_frequency_sq - damping_sq, min=1e-6)
            )

            decay = torch.exp(-alpha * propagation_time / 2)
            cosine = torch.cos(damped_frequency * propagation_time)
            sine = torch.sin(damped_frequency * propagation_time) / (
                damped_frequency + 1e-8
            )

            propagated_spectrum = decay * (
                state_spectrum * cosine
                + (velocity_spectrum + (alpha / 2) * state_spectrum) * sine
            )
            output = torch.fft.irfft2(
                propagated_spectrum, s=(self.H, self.W), norm="ortho"
            )

        return output.to(x.dtype)

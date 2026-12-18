"""Single-frame EIT fits and reusable, fixed-shape accelerated solvers."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

METHODS = ("TV", "TV+", "R-SIP", "R-SIP+", "QuantEIT", "QuantEIT+")


@dataclass(frozen=True)
class Settings:
    """Settings for the five simulated examples. TV and TV+ always share their update budget."""

    tv_steps: int = 500
    full_steps: int = 1000
    calibration_steps: int = 1000
    bias_steps: int = 250
    tv_lr: float = 0.01
    rsip_lr: float = 0.004
    quant_lr: float = 0.1046745739854279
    rsip_bias_lr: float = 0.035
    tv_weight: float = 0.0001
    prior_tv: float = 7.717284441861751e-5
    laplace: float = 7.322497522115339e-5
    l1: float = 0.000408593882609
    scale: float = 1.0355442655981493
    beta: float = 0.4756408330931703
    hidden: int = 128
    seed: int = 7

    def __post_init__(self):
        for name, value in vars(self).items():
            if name.endswith("_steps") or name == "hidden":
                if not isinstance(value, int) or value < 1:
                    raise ValueError(f"{name} must be a positive integer")
            elif (name in ("beta", "scale") or name.endswith("_lr")) and value <= 0:
                raise ValueError(f"{name} must be positive")
            elif name != "seed" and (not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and nonnegative")


class _ImagePrior(nn.Module):
    """Split the output logits into a feature projection and a pixel bias."""

    readout: nn.Linear

    def __init__(self, channels: int, pixels: int, scale: float):
        super().__init__()
        if channels < 1 or pixels < 1:
            raise ValueError("channels and pixels must be positive")
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("scale must be finite and positive")
        self.channels = channels
        self.scale = scale

    @property
    def bias(self) -> nn.Parameter:
        """The trainable pixel vector used for bias-only adaptation."""
        return self.readout.bias

    def _features(self, y: Tensor) -> Tensor:
        raise NotImplementedError

    def offset(self, y: Tensor) -> Tensor:
        """Project the features without adding the output bias."""
        if y.shape != (self.channels,):
            raise ValueError(f"Expected one voltage vector of shape ({self.channels},)")
        return F.linear(self._features(y), self.readout.weight)

    def activate(self, logits: Tensor) -> Tensor:
        """Map logits to a signed conductivity change centered at zero."""
        return self.scale * (torch.sigmoid(logits) - 0.5)

    def forward(self, y: Tensor) -> Tensor:
        return self.activate(self.offset(y) + self.bias)


class QuantEIT(_ImagePrior):
    """Two circuits with analytic expectation values and a linear readout.

    Voltages enter the reconstruction loss. The circuit features depend only
    on trainable angles, so a frozen projection can be reused across frames.
    """

    voltage_dependent = False

    def __init__(self, channels: int, pixels: int, scale: float = 2.0):
        super().__init__(channels, pixels, scale)
        self.angles = nn.Parameter(0.01 * torch.randn(2, 2))
        self.readout = nn.Linear(4, pixels)

    def _features(self, y: Tensor) -> Tensor:
        # Each circuit contributes [cos(a), cos(a) cos(b)] in that order.
        a, b = self.angles.cos().unbind(dim=1)
        return torch.stack((a, a * b), dim=1).flatten()


class RSIP(_ImagePrior):
    """Regularized shallow image prior with a voltage-dependent encoder.

    Even with frozen weights, each new frame needs its own feature projection.
    Set hidden=2000 for the width used in the tactile benchmark.
    """

    voltage_dependent = True

    def __init__(self, channels: int, pixels: int, scale: float = 2.0, hidden: int = 128):
        super().__init__(channels, pixels, scale)
        if hidden < 1:
            raise ValueError("hidden must be positive")
        self.encoder = nn.Linear(channels, hidden)
        self.readout = nn.Linear(hidden, pixels)

    def _features(self, y: Tensor) -> Tensor:
        return F.leaky_relu(self.encoder(y), negative_slope=0.01)


def _differences(x: Tensor):
    dx = F.pad(x[:, 1:] - x[:, :-1], (0, 1))
    dy = F.pad(x[1:] - x[:-1], (0, 0, 0, 1))
    return dx, dy, (dx.square() + dy.square() + 1e-10).sqrt()


def tv_gradient(x: Tensor) -> Tensor:
    """Adjoint of forward differences with zero outward flux."""
    dx, dy, norm = _differences(x)
    px, py = dx / norm, dy / norm
    return (px.roll(1, 1) - px + py.roll(1, 0) - py) / x.numel()


def _network_loss(x, A, y, kernel, cfg, weights):
    image = x[None, None]
    laplacian = F.conv2d(F.pad(image, (1, 1, 1, 1), "reflect"), kernel)
    residual = weights * (A @ x.flatten() - y) / cfg.beta
    return (
        cfg.beta * F.smooth_l1_loss(residual, torch.zeros_like(residual))
        + cfg.laplace * F.smooth_l1_loss(laplacian, torch.zeros_like(laplacian))
        + cfg.prior_tv * _differences(x)[2].mean()
        + cfg.l1 * x.abs().mean()
    )


def _adam_step(x, gradient, m, v, factors):
    """Adam with device-resident bias corrections for CUDA Graph replay."""
    m.lerp_(gradient, 0.1)
    v.mul_(0.999).addcmul_(gradient, gradient, value=0.001)
    lr, correction = factors.unbind()
    x.sub_((m * lr) / (v.sqrt() / correction + 1e-8))


class Solver:
    """Construct once per operator. Each call starts from a fixed initial state.

    A has shape (channels, pixels), where pixels form a row-major square grid.
    The network fits accept one positive residual weight per channel.
    For a network + method, supply a separate calibration vector. A solver
    owns mutable buffers. Serialize calls or create one instance per stream.
    """

    def __init__(self, method: str, A: Tensor, y_cal: Tensor | None = None, *,
                 weights: Tensor | None = None, settings: Settings = Settings(), graph: bool = False):
        if method not in METHODS:
            raise ValueError(f"Choose one of {METHODS}")
        if A.ndim != 2 or not A.is_floating_point() or A.numel() == 0:
            raise ValueError("A must be a nonempty floating point matrix")
        self.A = A.detach().to(dtype=torch.float32).contiguous().clone()
        self.n = math.isqrt(A.shape[1])
        if self.n**2 != A.shape[1] or self.n < 2 or not torch.isfinite(self.A).all():
            raise ValueError("A must be finite and describe a square grid of side >= 2")
        self.method = method
        self.cfg = settings
        self.plus = method.endswith("+")
        self.family = method.rstrip("+")
        self.graph = None
        if graph and (not A.is_cuda or not self.plus):
            raise ValueError("CUDA Graph replay requires a + method and a CUDA operator")
        self.y = self.A.new_zeros(A.shape[0])
        self.weights = torch.ones_like(self.y) if weights is None else self._voltage(weights).clone()
        if not torch.isfinite(self.weights).all() or (self.weights <= 0).any():
            raise ValueError("Channel weights must be finite and positive")
        self.kernel = self.A.new_tensor([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]]).view(1, 1, 3, 3)
        if self.family != "TV":
            self.lr = settings.rsip_lr if self.family == "R-SIP" else settings.quant_lr
        if self.plus:
            self._prepare(y_cal)
            if graph:
                self._capture()

    def _voltage(self, y):
        if y is None or y.shape != self.y.shape or not y.is_floating_point():
            raise ValueError(f"Expected one floating point vector of length {len(self.y)}")
        return y.detach().to(self.A)

    def _network(self):
        # Create each full fit and calibration from the same CPU seed.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.cfg.seed)
            model = (RSIP(*self.A.shape, scale=self.cfg.scale, hidden=self.cfg.hidden)
                     if self.family == "R-SIP" else QuantEIT(*self.A.shape, scale=self.cfg.scale))
        return model.to(self.A)

    def _loss(self, x):
        return _network_loss(x.view(self.n, self.n), self.A, self.y, self.kernel, self.cfg, self.weights)

    @torch.enable_grad()
    def _fit_network(self, steps):
        model = self._network()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr, foreach=False)
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            self._loss(model(self.y)).backward()
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return model.requires_grad_(False)

    @torch.enable_grad()
    def _full_tv(self):
        x = self.A.new_zeros(self.n, self.n, requires_grad=True)
        optimizer = torch.optim.Adam([x], lr=self.cfg.tv_lr, foreach=False)
        for _ in range(self.cfg.tv_steps):
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(self.A @ x.flatten(), self.y)
            loss = loss + self.cfg.tv_weight * _differences(x)[2].mean()
            loss.backward()
            optimizer.step()
        return x.detach()

    def _prepare(self, y_cal):
        if self.family == "TV":
            self.initial = self.A.new_zeros(self.A.size(1))
            self.transpose = self.A.T.contiguous()
            self.steps, lr = self.cfg.tv_steps, self.cfg.tv_lr
        else:
            self.y.copy_(self._voltage(y_cal))
            if not torch.isfinite(self.y).all():
                raise ValueError("Calibration voltage must be finite")
            self.model = self._fit_network(self.cfg.calibration_steps)
            self.initial = self.model.bias.detach().clone()
            self.offset = self.model.offset(self.y)
            self.steps = self.cfg.bias_steps
            lr = self.cfg.rsip_bias_lr if self.family == "R-SIP" else self.cfg.quant_lr
        self.x = self.initial.clone()
        self.m = torch.zeros_like(self.x)
        self.v = torch.zeros_like(self.x)
        self.schedule = self.A.new_tensor([
            (lr / (1 - 0.9**t), math.sqrt(1 - 0.999**t))
            for t in range(1, self.steps + 1)
        ])
        # The graph always reads the same addresses. Copy the next block's
        # correction factors in before replay, keeping both Adam moments.
        self.block = min(5, self.steps)
        self.factors = self.schedule[:self.block].clone()

    @torch.no_grad()
    def _reset(self):
        self.x.copy_(self.initial)
        self.m.zero_()
        self.v.zero_()
        if self.family == "R-SIP":
            self.offset.copy_(self.model.offset(self.y))

    @torch.no_grad()
    def _updates(self, factors):
        for coeff in factors.unbind():
            if self.family == "TV":
                residual = self.A @ self.x - self.y
                grad = (2 / self.y.numel()) * (self.transpose @ residual)
                grad.add_(tv_gradient(self.x.view(self.n, self.n)).flatten(),
                          alpha=self.cfg.tv_weight)
            else:
                with torch.enable_grad():
                    bias = self.x.detach().requires_grad_()
                    loss = self._loss(self.model.activate(self.offset + bias))
                    grad, = torch.autograd.grad(loss, bias)
            _adam_step(self.x, grad, self.m, self.v, coeff)

    def _capture(self):
        with torch.cuda.device(self.A.device):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                self._reset()
                for _ in range(3):
                    self._updates(self.factors)
                self._reset()
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=stream):
                    self._updates(self.factors)
            torch.cuda.current_stream().wait_stream(stream)

    @torch.no_grad()
    def __call__(self, y: Tensor) -> Tensor:
        """Return a fresh (side, side) tensor of signed conductivity changes."""
        self.y.copy_(self._voltage(y))
        if not self.plus:
            if self.family == "TV":
                return self._full_tv()
            return self._fit_network(self.cfg.full_steps)(self.y).view(self.n, self.n)

        self._reset()
        if self.graph is None:
            self._updates(self.schedule)
        else:
            for chunk in self.schedule.split(self.block):
                if len(chunk) == self.block:
                    self.factors.copy_(chunk)
                    self.graph.replay()
                else:
                    self._updates(chunk)
        result = self.x.clone() if self.family == "TV" else self.model.activate(self.offset + self.x)
        return result.view(self.n, self.n)

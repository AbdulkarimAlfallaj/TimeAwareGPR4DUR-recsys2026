"""Custom kernel classes for spatio-temporal GP.

Implements product and additive kernel compositions that combine
spatial (item embedding) and temporal (timestamp) information.
"""

import jax.numpy as jnp
from tensorflow_probability.substrates import jax as tfp

psd_kernels = tfp.math.psd_kernels


class TemporalExponentialKernel(psd_kernels.PositiveSemidefiniteKernel):
    """Exponential temporal kernel: k(ti, tj) = exp(-|ti - tj| / tau).

    Operates on 1D timestamp inputs.
    """

    def __init__(self, tau_seconds: float = 2592000.0, name: str = 'TemporalExponential'):
        parameters = dict(locals())
        self._tau_seconds = max(float(tau_seconds), 1e-6)  # Allow small tau for normalized timestamps
        super().__init__(
            feature_ndims=1,
            dtype=jnp.float32,
            name=name,
            parameters=parameters,
        )

    @property
    def tau_seconds(self):
        return self._tau_seconds

    def _batch_shape_tensor(self):
        return jnp.array([], dtype=jnp.int32)

    def _apply(self, x1, x2, example_ndims=0):
        # x1, x2 are 1D timestamps
        diff = jnp.abs(x1 - x2)
        # Sum over feature dims (should be 1)
        diff_sum = jnp.sum(diff, axis=-1)
        result = jnp.exp(-diff_sum / self._tau_seconds)
        # Floor to prevent collapse to zero
        return jnp.maximum(result, 1e-6)

    def _matrix(self, x1, x2):
        # x1: (..., n, 1), x2: (..., m, 1) — handles arbitrary batch dims
        diff = jnp.abs(x1[..., :, None, :] - x2[..., None, :, :])
        diff_sum = jnp.sum(diff, axis=-1)
        result = jnp.exp(-diff_sum / self._tau_seconds)
        return jnp.maximum(result, 1e-6)


class ProductSpatioTemporalKernel(psd_kernels.PositiveSemidefiniteKernel):
    """Product kernel: k((xi,ti), (xj,tj)) = k_space(xi, xj) * k_time(ti, tj).

    Separable spatio-temporal kernel composition.
    """

    def __init__(self, spatial_kernel, temporal_kernel,
                 spatial_dims: int = 16, name: str = 'ProductSpatioTemporal'):
        parameters = dict(locals())
        self._spatial_kernel = spatial_kernel
        self._temporal_kernel = temporal_kernel
        self._spatial_dims = spatial_dims
        super().__init__(
            feature_ndims=1,
            dtype=jnp.float32,
            name=name,
            parameters=parameters,
        )

    def _batch_shape_tensor(self):
        return jnp.array([], dtype=jnp.int32)

    def _apply(self, x1, x2, example_ndims=0):
        x1_space = x1[..., :self._spatial_dims]
        x1_time = x1[..., self._spatial_dims:]
        x2_space = x2[..., :self._spatial_dims]
        x2_time = x2[..., self._spatial_dims:]
        k_s = self._spatial_kernel.apply(x1_space, x2_space, example_ndims)
        k_t = self._temporal_kernel.apply(x1_time, x2_time, example_ndims)
        return k_s * k_t

    def _matrix(self, x1, x2):
        x1_space = x1[..., :self._spatial_dims]
        x1_time = x1[..., self._spatial_dims:]
        x2_space = x2[..., :self._spatial_dims]
        x2_time = x2[..., self._spatial_dims:]
        k_s = self._spatial_kernel.matrix(x1_space, x2_space)
        k_t = self._temporal_kernel.matrix(x1_time, x2_time)
        return k_s * k_t


class AdditiveSpatioTemporalKernel(psd_kernels.PositiveSemidefiniteKernel):
    """Additive kernel: k = k_space(xi, xj) + alpha * k_time(ti, tj).

    Allows spatial and temporal components to contribute independently.
    """

    def __init__(self, spatial_kernel, temporal_kernel,
                 alpha: float = 1.0, spatial_dims: int = 16,
                 name: str = 'AdditiveSpatioTemporal'):
        parameters = dict(locals())
        self._spatial_kernel = spatial_kernel
        self._temporal_kernel = temporal_kernel
        self._alpha = float(alpha)
        self._spatial_dims = spatial_dims
        super().__init__(
            feature_ndims=1,
            dtype=jnp.float32,
            name=name,
            parameters=parameters,
        )

    def _batch_shape_tensor(self):
        return jnp.array([], dtype=jnp.int32)

    def _apply(self, x1, x2, example_ndims=0):
        x1_space = x1[..., :self._spatial_dims]
        x1_time = x1[..., self._spatial_dims:]
        x2_space = x2[..., :self._spatial_dims]
        x2_time = x2[..., self._spatial_dims:]
        k_s = self._spatial_kernel.apply(x1_space, x2_space, example_ndims)
        k_t = self._temporal_kernel.apply(x1_time, x2_time, example_ndims)
        return k_s + self._alpha * k_t

    def _matrix(self, x1, x2):
        x1_space = x1[..., :self._spatial_dims]
        x1_time = x1[..., self._spatial_dims:]
        x2_space = x2[..., :self._spatial_dims]
        x2_time = x2[..., self._spatial_dims:]
        k_s = self._spatial_kernel.matrix(x1_space, x2_space)
        k_t = self._temporal_kernel.matrix(x1_time, x2_time)
        return k_s + self._alpha * k_t

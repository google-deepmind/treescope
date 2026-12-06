# Copyright 2024 The Treescope Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from jax import numpy as jnp
import jax
import treescope.external.jax_support
from . import helpers


class JaxSupportTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("bfloat16", jnp.bfloat16), ("float32", jnp.float32)
  )
  def test_compute_summary(self, dtype):
    expected = " ≈5e-05 ±2.9e-05 [≥5e-06, ≤9.5e-05] nonzero:10"
    inp = jnp.arange(10, dtype=dtype) * 1e-5 + 5e-6
    self.assertEqual(
        treescope.external.jax_support.summarize_array_data(inp), expected
    )

  def test_summarize_prng_key(self):
    keys = jax.random.split(jax.random.key(0, impl="threefry2x32"), 10)
    summarized = treescope.external.jax_support.summarize_array_data(keys)
    self.assertEqual(summarized, "")

    full_summary = helpers.ensure_text(
        treescope.external.jax_support.JAXArrayAdapter().get_array_summary(
            keys, fast=False
        )
    )
    self.assertEqual(full_summary, "jax.Array key<fry>(10,)")

  def test_faster_array_repr_large_prng_key_array(self):
    keys = jax.random.split(jax.random.key(0, impl="threefry2x32"), 1001)

    rendered = treescope.external.jax_support.faster_array_repr(keys)

    self.assertEqual(rendered, repr(keys))

  def test_truncate_explicitly_sharded_array(self):
    # Regression test for https://github.com/google-deepmind/treescope/issues/70
    if not hasattr(jax.sharding, "AxisType") or not hasattr(
        jax.sharding, "auto_axes"
    ):
      self.skipTest("Explicit sharding is not available in this JAX version.")
    if jax.device_count() < 2:
      self.skipTest(
          "Needs at least 2 devices (for example, set"
          " XLA_FLAGS=--xla_force_host_platform_device_count=4)."
      )
    num_devices = 4 if jax.device_count() >= 4 else 2
    mesh = jax.make_mesh(
        (num_devices,),
        ("tp",),
        axis_types=(jax.sharding.AxisType.Explicit,),
        devices=jax.devices()[:num_devices],
    )
    array = jax.device_put(
        jnp.arange(100 * 100, dtype=jnp.float32).reshape(100, 100),
        jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("tp")),
    )

    # Force the jitted path, which is what large arrays use.
    with mock.patch.object(
        treescope.external.jax_support, "SUMMARIZE_USING_NUMPY_THRESHOLD", 0
    ):
      truncated, valid = treescope.external.jax_support.truncate_array_and_mask(
          array, jnp.ones((1, 1), dtype=bool), (3, 3)
      )

    # 3 edge items on each side plus one placeholder in the middle.
    self.assertEqual(truncated.shape, (7, 7))
    self.assertEqual(valid.shape, (7, 7))
    self.assertEqual(float(truncated[0, 0]), 0.0)
    self.assertEqual(float(truncated[0, -1]), 99.0)
    self.assertEqual(float(truncated[-1, -1]), 100 * 100 - 1)
    self.assertFalse(bool(valid[3, 3]))
    self.assertTrue(bool(valid[0, 0]))


if __name__ == "__main__":
  absltest.main()

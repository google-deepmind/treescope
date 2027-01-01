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

"""Tests for NDArray adapters and array visualization."""

from logging import warn, warning
import re
import warnings

from absl.testing import absltest
from absl.testing import parameterized
import jax.numpy as jnp
import numpy as np
import torch
import treescope
from treescope import ndarray_adapters
from treescope import type_registries
from . import helpers


class NdarrayAdaptersTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    type_registries.update_registries_for_imports()

  @parameterized.product(
      array_type=["jax", "torch"],
      dtype=[np.int32, np.float32, np.bool_],
  )
  def test_adapter_positional_numpy_consistency(self, array_type, dtype):

    reshaped_arange = np.arange(19 * 23).reshape((19, 23))

    if dtype == np.bool_:
      array_np = (reshaped_arange % 2) == 0
    else:
      array_np = reshaped_arange.astype(dtype)

    mask_np = (reshaped_arange % 3) != 0

    if array_type == "jax":
      array = jnp.array(array_np)
      mask = jnp.array(mask_np)
    elif array_type == "torch":
      array = torch.tensor(array_np)
      mask = torch.tensor(mask_np)
    else:
      raise ValueError(f"Unsupported array_type: {array_type}")

    np_adapter = type_registries.lookup_ndarray_adapter(array_np)
    self.assertIsNotNone(np_adapter)

    cur_adapter = type_registries.lookup_ndarray_adapter(array)
    self.assertIsNotNone(cur_adapter)

    with self.subTest("axis_info"):
      self.assertEqual(
          np_adapter.get_axis_info_for_array_data(array_np),
          cur_adapter.get_axis_info_for_array_data(array),
      )

    with self.subTest("data_untruncated_unmasked"):
      data_out_np, mask_out_np = np_adapter.get_array_data_with_truncation(
          array=array_np, mask=None, edge_items_per_axis=(None, None)
      )
      data_out, mask_out = cur_adapter.get_array_data_with_truncation(
          array=array, mask=None, edge_items_per_axis=(None, None)
      )
      np.testing.assert_array_equal(data_out_np, data_out)
      np.testing.assert_array_equal(mask_out_np, mask_out)

    with self.subTest("data_untruncated_masked"):
      data_out_np, mask_out_np = np_adapter.get_array_data_with_truncation(
          array=array_np, mask=mask_np, edge_items_per_axis=(None, None)
      )
      data_out, mask_out = cur_adapter.get_array_data_with_truncation(
          array=array, mask=mask, edge_items_per_axis=(None, None)
      )
      np.testing.assert_array_equal(data_out_np, data_out)
      np.testing.assert_array_equal(mask_out_np, mask_out)

    with self.subTest("data_semitruncated_unmasked"):
      data_out_np, mask_out_np = np_adapter.get_array_data_with_truncation(
          array=array_np, mask=None, edge_items_per_axis=(2, None)
      )
      data_out, mask_out = cur_adapter.get_array_data_with_truncation(
          array=array, mask=None, edge_items_per_axis=(2, None)
      )
      np.testing.assert_array_equal(data_out_np, data_out)
      np.testing.assert_array_equal(mask_out_np, mask_out)

    with self.subTest("data_semitruncated_unmasked"):
      data_out_np, mask_out_np = np_adapter.get_array_data_with_truncation(
          array=array_np, mask=mask_np, edge_items_per_axis=(2, None)
      )
      data_out, mask_out = cur_adapter.get_array_data_with_truncation(
          array=array, mask=mask, edge_items_per_axis=(2, None)
      )
      np.testing.assert_array_equal(data_out_np, data_out)
      np.testing.assert_array_equal(mask_out_np, mask_out)

    with self.subTest("data_truncated_unmasked"):
      data_out_np, mask_out_np = np_adapter.get_array_data_with_truncation(
          array=array_np, mask=None, edge_items_per_axis=(2, 4)
      )
      data_out, mask_out = cur_adapter.get_array_data_with_truncation(
          array=array, mask=None, edge_items_per_axis=(2, 4)
      )
      np.testing.assert_array_equal(data_out_np, data_out)
      np.testing.assert_array_equal(mask_out_np, mask_out)

    with self.subTest("data_truncated_unmasked"):
      data_out_np, mask_out_np = np_adapter.get_array_data_with_truncation(
          array=array_np, mask=mask_np, edge_items_per_axis=(2, 4)
      )
      data_out, mask_out = cur_adapter.get_array_data_with_truncation(
          array=array, mask=mask, edge_items_per_axis=(2, 4)
      )
      np.testing.assert_array_equal(data_out_np, data_out)
      np.testing.assert_array_equal(mask_out_np, mask_out)

    with self.subTest("data_truncated_broadcast_mask"):
      data_out_np, mask_out_np = np_adapter.get_array_data_with_truncation(
          array=array_np, mask=mask_np[0, :], edge_items_per_axis=(3, 7)
      )
      data_out, mask_out = cur_adapter.get_array_data_with_truncation(
          array=array, mask=mask[0, :], edge_items_per_axis=(3, 7)
      )
      np.testing.assert_array_equal(data_out_np, data_out)
      np.testing.assert_array_equal(mask_out_np, mask_out)

    for fast in (True, False):
      with self.subTest("summary_fast" if fast else "summary_slow"):
        summary_info_np = helpers.ensure_text(
            np_adapter.get_array_summary(array_np, fast=fast)
        )
        summary_info = helpers.ensure_text(
            cur_adapter.get_array_summary(array, fast=fast)
        )
        self.assertEqual(
            summary_info_np.split(" ", 1)[1], summary_info.split(" ", 1)[1]
        )

  def test_labels_for_missing_axis_names_are_ignored(self):
    array = np.arange(12).reshape((3, 4))
    with self.subTest("missing_names_ignored"):
      res = treescope.render_array(
          array,
          axis_item_labels={0: ["a", "b", "c"], "missing": ["x"]},
          axis_labels={1: "columns", "missing": "foo"},
      )
      html = treescope.render_to_html(res, compressed=False)
      self.assertIn("columns", html)
      self.assertNotIn("missing", html)

    with self.subTest("missing_positions_not_ignored"):
      with self.assertRaisesRegex(
          ValueError, "Axis position 5 is out of range"
      ):
        treescope.render_array(array, axis_item_labels={5: ["y"]})
      with self.assertRaisesRegex(
          ValueError, "Axis position 5 is out of range"
      ):
        treescope.render_array(array, axis_labels={5: "bar"})

  def test_rendering_without_finite_values_has_finite_bounds(self):
    # Infinite colormap bounds would be emitted as `Infinity`, which isn't
    # valid JSON and prevents the array from rendering.
    all_nan = np.full((3, 4), np.nan, dtype=np.float32)
    arange = np.arange(12, dtype=np.float32).reshape((3, 4))
    cases = {
        "all_nan": dict(array=all_nan),
        "all_masked": dict(
            array=arange, valid_mask=np.zeros((3, 4), dtype=bool)
        ),
        "all_nan_with_vmin": dict(array=all_nan, vmin=1.0),
    }
    for name, kwargs in cases.items():
      with self.subTest(name):
        res = treescope.render_array(**kwargs, around_zero=False)
        html = treescope.render_to_html(res, compressed=False)
        self.assertNotIn("Infinity", html)

  def test_rendering_with_infinite_bounds_raises(self):
    array = np.arange(12, dtype=np.float32).reshape((3, 4))
    with self.assertRaisesRegex(ValueError, "not JSON compliant"):
      treescope.render_array(array, vmax=np.inf)

  @parameterized.named_parameters(
      ("int8_overflow", np.array([[12, -12], [12, -12]], dtype=np.int8), 12.0),
      ("int8_min", np.array([[100, -100], [127, -128]], dtype=np.int8), 128.0),
      (
          "int16_min",
          np.array([[200, -200], [30000, -32768]], dtype=np.int16),
          32768.0,
      ),
      (
          "int32_large",
          np.array([[50_000, -50_000], [100_000, -100_000]], dtype=np.int32),
          100_000.0,
      ),
      ("int64", np.array([[10, -10], [20, -20]], dtype=np.int64), 20.0),
      ("uint8", np.array([[0, 10], [15, 20]], dtype=np.uint8), 20.0),
      ("bool", np.array([[True, False], [False, True]], dtype=bool), 1.0),
      ("int8_zeros", np.zeros((2, 2), dtype=np.int8), 0.0),
  )
  def test_render_integer_and_bool_as_continuous(self, array, expected_max_abs):
    import json  # pylint: disable=g-import-not-at-top
    from treescope._internal import arrayviz_impl  # pylint: disable=g-import-not-at-top

    for trim_outliers in (True, False):
      with self.subTest(trim_outliers=trim_outliers):
        fig = treescope.render_array(
            array, continuous=True, trim_outliers=trim_outliers
        )
        match = re.search(
            r'<script type="application/json">(.*?)</script>',
            fig.treescope_part.html_src,
            re.DOTALL,
        )
        self.assertIsNotNone(match)
        cfg = json.loads(match.group(1))
        cmap = cfg["colormapConfig"]
        self.assertEqual(cmap["rawMaxAbs"], expected_max_abs)
        if expected_max_abs > 0:
          self.assertLess(cmap["min"], 0.0)
          self.assertGreater(cmap["max"], 0.0)
          self.assertAlmostEqual(cmap["min"], -cmap["max"])
        else:
          self.assertEqual(cmap["min"], 0.0)
          self.assertEqual(cmap["max"], 0.0)

    # Also verify direct calls to infer_vmin_vmax and infer_abs_min_max.
    mask = np.ones_like(array, dtype=bool)
    vmin, vmax = arrayviz_impl.infer_vmin_vmax(
        array, mask, vmin=None, vmax=None, around_zero=True, trim_outliers=True
    )
    self.assertTrue(np.isfinite(vmin) and np.isfinite(vmax))
    self.assertLessEqual(vmin, vmax)
    _, raw_max_abs = arrayviz_impl.infer_abs_min_max(array, mask)
    self.assertEqual(float(raw_max_abs), expected_max_abs)

  def test_infer_vmin_vmax_float16_does_not_overflow_outliers(self):
    from treescope._internal import arrayviz_impl  # pylint: disable=g-import-not-at-top

    arr = np.array([1.0] * 100 + [300.0], dtype=np.float16)
    mask = np.ones_like(arr, dtype=bool)
    vmin, vmax = arrayviz_impl.infer_vmin_vmax(
        arr, mask, vmin=None, vmax=None, around_zero=True, trim_outliers=True
    )
    self.assertTrue(np.isfinite(vmin) and np.isfinite(vmax))
    self.assertLess(vmax, 100.0)

  def test_edge_items_must_be_positive(self):
    array = np.zeros((3, 100_000), dtype=np.float32)
    with self.subTest("explicit"):
      with self.assertRaisesRegex(ValueError, "minimum_edge_items"):
        treescope.render_array(
            array, truncate=True, maximum_size=20, minimum_edge_items=0
        )
    with self.subTest("explicit_without_truncation"):
      # minimum_edge_items is ignored when not truncating.
      res = treescope.render_array(
          array[:, :10], truncate=False, minimum_edge_items=0
      )
      self.assertTrue(hasattr(res, "_repr_html_"))
    with self.subTest("automatic"):
      with self.assertRaisesRegex(ValueError, "edge_items"):
        treescope.ArrayAutovisualizer(edge_items=0)

  @parameterized.product(array_type=["numpy", "jax", "torch"])
  def test_summary_bounds_ignore_infinities(self, array_type):
    array_np = np.array(
        [1.0, 2.0, np.nan, np.inf, -np.inf, 7.0], dtype=np.float32
    )
    if array_type == "numpy":
      array = array_np
    elif array_type == "jax":
      array = jnp.array(array_np)
    elif array_type == "torch":
      array = torch.tensor(array_np)
    else:
      raise ValueError(f"Unsupported array_type: {array_type}")

    adapter = type_registries.lookup_ndarray_adapter(array)
    summary = helpers.ensure_text(adapter.get_array_summary(array, fast=False))
    self.assertEqual(
        summary.split(" ", 1)[1],
        "float32(6,) ≈3.3 ±2.6 [≥1.0, ≤7.0] nonzero:6 nan:1 inf:1 -inf:1",
    )

  def test_pytorch_named_axes_info(self):
    if not hasattr(torch.Tensor, "rename"):
      self.skipTest("PyTorch named tensors are not supported in this version")
    data = np.arange(19 * 23).reshape((19, 23))
    with warnings.catch_warnings():
      warnings.filterwarnings(
          "ignore",
          category=UserWarning,
          module="torch",
          message=re.escape(
              "Named tensors and all their associated APIs are an experimental"
              " feature and subject to change."
          ),
      )
      array = torch.tensor(data).rename("foo", None)
      adapter = type_registries.lookup_ndarray_adapter(array)
      self.assertIsNotNone(adapter)
      self.assertEqual(
          adapter.get_axis_info_for_array_data(array),
          (
              ndarray_adapters.NamedPositionalAxisInfo(0, "foo", 19),
              ndarray_adapters.PositionalAxisInfo(1, 23),
          ),
      )

  @parameterized.product(
      array_type=["numpy", "jax", "torch"],
      dtype=[np.int32, np.float32, np.bool_],
  )
  def test_array_rendering_without_error(self, array_type, dtype):
    reshaped_arange = np.arange(19 * 23).reshape((19, 23))

    if dtype == np.bool_:
      array_np = (reshaped_arange % 2) == 0
    else:
      array_np = reshaped_arange.astype(dtype)

    if array_type == "numpy":
      array = array_np
    elif array_type == "jax":
      array = jnp.array(array_np)
    elif array_type == "torch":
      array = torch.tensor(array_np)
    else:
      raise ValueError(f"Unsupported array_type: {array_type}")

    with self.subTest("explicit_unmasked"):
      res = treescope.render_array(array)
      self.assertTrue(hasattr(res, "_repr_html_"))

    with self.subTest("explicit_masked"):
      res = treescope.render_array(array, valid_mask=array > 100)
      self.assertTrue(hasattr(res, "_repr_html_"))

    with self.subTest("explicit_masked_truncated"):
      res = treescope.render_array(
          array, valid_mask=array > 100, truncate=True, maximum_size=100
      )
      self.assertTrue(hasattr(res, "_repr_html_"))

    with self.subTest("automatic"):
      with treescope.active_autovisualizer.set_scoped(
          treescope.ArrayAutovisualizer()
      ):
        res = treescope.render_to_html(
            array, ignore_exceptions=False, compressed=False
        )
        self.assertIsInstance(res, str)
        self.assertIn("arrayviz", res)

  @parameterized.product(array_type=["numpy", "jax", "torch"])
  def test_empty_array_rendering(self, array_type):
    array_np = np.zeros((0, 500), dtype=np.float32)
    if array_type == "numpy":
      array = array_np
    elif array_type == "jax":
      array = jnp.array(array_np)
    elif array_type == "torch":
      array = torch.tensor(array_np)
    else:
      raise ValueError(f"Unsupported array_type: {array_type}")

    with self.subTest("explicit"):
      with self.assertRaisesRegex(ValueError, "Cannot render an empty array"):
        treescope.render_array(array)

    with self.subTest("automatic"):
      with treescope.active_autovisualizer.set_scoped(
          treescope.ArrayAutovisualizer()
      ):
        res = treescope.render_to_html(
            [array], ignore_exceptions=False, compressed=False
        )
        self.assertIsInstance(res, str)
        self.assertNotIn("arrayviz", res)


if __name__ == "__main__":
  absltest.main()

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

"""Tests for opt-in rendering of a single IPython cell."""

from unittest import mock

from absl.testing import absltest
import treescope

try:
  import IPython
  from IPython.core.interactiveshell import InteractiveShell
except ImportError:
  IPython = None


class TreescopeMagicTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    if IPython is None:
      self.skipTest("Requires IPython.")
    self.shell = InteractiveShell(history_file=":memory:")
    self.html = self.shell.display_formatter.formatters["text/html"]
    self.outputs = []
    self.shell.displayhook.write_format_data = (
        lambda data, metadata: self.outputs.append(data)
    )
    with mock.patch.object(IPython, "get_ipython", return_value=self.shell):
      treescope.register_treescope_magic()

  def test_single_cell_keeps_original_output_in_history(self):
    value = {"result": [1, 2, 3]}
    self.shell.user_ns["value"] = value
    self.shell.run_cell("value", store_history=True)
    self.assertNotIn("text/html", self.outputs[-1])
    number = self.shell.execution_count
    self.shell.run_cell("%%treescope\nvalue", store_history=True)
    self.assertLen(self.outputs, 2)
    self.assertIn("text/html", self.outputs[-1])
    self.assertIs(self.shell.user_ns["Out"][number], value)
    self.shell.run_cell("value", store_history=True)
    self.assertNotIn("text/html", self.outputs[-1])

  def test_can_combine_with_autovisualize(self):
    with mock.patch.object(IPython, "get_ipython", return_value=self.shell):
      treescope.register_autovisualize_magic()
    self.shell.user_ns["treescope"] = treescope
    with treescope.active_autovisualizer.set_scoped(None):
      self.shell.run_cell(
          "%%treescope\n%%autovisualize\n"
          "current = treescope.active_autovisualizer.get()\n[1, 2]"
      )
      self.assertIs(
          self.shell.user_ns["current"],
          treescope.default_magic_autovisualizer.get(),
      )
      self.assertIn("text/html", self.outputs[-1])
      self.assertIsNone(treescope.active_autovisualizer.get())
    self.assertIsNone(self.html.for_type(object))

  def test_respects_specific_printer_and_restores_fallback_on_error(self):
    def fallback(value):
      return "original"

    self.html.for_type(object, fallback)
    self.html.for_type(list, lambda value: "custom list")
    self.shell.run_cell("%%treescope\n[1, 2]")
    self.assertEqual(self.outputs[-1]["text/html"], "custom list")
    self.assertIs(self.html.for_type(object), fallback)

    with mock.patch.object(self.shell, "showtraceback") as traceback:
      self.shell.run_cell("%%treescope\nraise ValueError('test')")
    traceback.assert_called_once()
    self.assertIs(self.html.for_type(object), fallback)


if __name__ == "__main__":
  absltest.main()

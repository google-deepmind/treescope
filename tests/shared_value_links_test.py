"""Regression cases for the optional shared-object HTML representation."""

import html.parser
import re
import unittest

import numpy as np
import treescope


class _MarkupReferences(html.parser.HTMLParser):

  def __init__(self, markup):
    super().__init__()
    self.anchor_ids = []
    self.link_ids = []
    self.link_labels = []
    self.clipboard_values = []
    self._inside_link = False
    self.feed(markup)

  def handle_starttag(self, tag, attrs):
    attrs = dict(attrs)
    if tag == "span" and attrs.get("class") == "treescope-shared-anchor":
      self.anchor_ids.append(attrs["id"])
    if tag == "a" and "data-shared-target" in attrs:
      identity = attrs["data-shared-target"]
      if attrs["href"] != "#" + identity:
        raise AssertionError("link target does not match its href")
      self.link_ids.append(identity)
      self._inside_link = True
    if "data-copy" in attrs:
      self.clipboard_values.append(attrs["data-copy"])

  def handle_data(self, data):
    if self._inside_link:
      self.link_labels.append(data)

  def handle_endtag(self, tag):
    if tag == "a":
      self._inside_link = False


def _render_once(value, **kwargs):
  return treescope.render_to_html(
      value, render_shared_once=True, compressed=False, **kwargs
  )


class SharedValueLinksTest(unittest.TestCase):

  def test_links_to_one_rendering_and_isolates_outputs(self):
    arr = np.arange(32)
    tree = {"first": arr, "remaining": [arr] * 5}
    first = _MarkupReferences(_render_once(tree))
    second = _MarkupReferences(_render_once(tree))
    self.assertEqual(len(first.anchor_ids), 1)
    self.assertEqual(first.link_ids, first.anchor_ids * 5)
    self.assertEqual(first.link_labels, ["Shared ndarray: ['first']"] * 5)
    self.assertTrue(set(first.anchor_ids).isdisjoint(second.anchor_ids))

  def test_equal_objects_are_not_aliased_and_cycles_remain(self):
    arr = np.arange(5)
    separate = _MarkupReferences(_render_once([arr, arr.copy()]))
    self.assertEqual(separate.anchor_ids, [])
    self.assertEqual(separate.link_ids, [])
    recursive = []
    recursive.append(recursive)
    output = _render_once(recursive)
    self.assertIn("cyclic reference to list", output)
    self.assertEqual(_MarkupReferences(output).link_ids, [])

  def test_copy_paths_follow_first_visible_render(self):
    class Reordered:
      def __init__(self):
        self.first = self.second = self.third = {"payload": np.arange(8)}

      def __treescope_repr__(self, path, subtree):
        subtree(self.first, path + ".first")  # Deliberately not emitted.
        second = subtree(self.second, path + ".second")
        third = subtree(self.third, path + ".third")
        return treescope.rendering_parts.siblings(
            third.renderable, third.annotations,
            second.renderable, second.annotations,
        )

    output = _MarkupReferences(_render_once(Reordered()))
    self.assertEqual(len(output.anchor_ids), 1)
    self.assertEqual(output.link_ids, output.anchor_ids)
    self.assertEqual(output.link_labels, ["Shared dict: .third"])
    self.assertIn(".third['payload']", output.clipboard_values)
    self.assertNotIn(".first['payload']", output.clipboard_values)

  def test_roundtrip_mode_is_unchanged(self):
    def normalize(text):
      return re.sub(r"treescope_out_[0-9a-f]{32}", "treescope_out_test", text)

    arr = np.arange(8)
    value = {"first": arr, "second": arr}
    def without_addresses(text):
      return re.sub(r"(?<=obj at )0x[0-9a-f]+", "<address>", normalize(text))

    expected = treescope.render_to_html(
        value, roundtrip_mode=True, compressed=False
    )
    actual = _render_once(value, roundtrip_mode=True)
    self.assertEqual(without_addresses(actual), without_addresses(expected))


if __name__ == "__main__":
  unittest.main()

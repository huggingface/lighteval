# MIT License

# Copyright (c) 2024 The HuggingFace Team

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import unittest

from lighteval.utils.utils import has_unfinished_reasoning, remove_reasoning_tags, remove_unfinished_reasoning


class TestRemoveReasoningTags(unittest.TestCase):
    def test_remove_reasoning_tags(self):
        text = "<think> Reasoning section </think> Answer section"
        tag_pairs = [("<think>", "</think>")]
        result = remove_reasoning_tags(text, tag_pairs)
        self.assertEqual(result, " Answer section")

    def test_remove_multiple_tags(self):
        text = "<think> Reasoning </think> Interlude <think> More reasoning </think> Answer"
        tag_pairs = [("<think>", "</think>")]
        result = remove_reasoning_tags(text, tag_pairs)
        self.assertEqual(result, " Interlude  Answer")

    def test_no_tags(self):
        text = "No reasoning tags here."
        tag_pairs = [("<think>", "</think>")]
        result = remove_reasoning_tags(text, tag_pairs)
        self.assertEqual(result, "No reasoning tags here.")

    def test_empty_text(self):
        text = ""
        tag_pairs = [("<think>", "</think>")]
        result = remove_reasoning_tags(text, tag_pairs)
        self.assertEqual(result, "")

    def test_no_opening_tag(self):
        text = "No opening tag <think> Reasoning section. </think> Answer section"
        tag_pairs = [("<think>", "</think>")]
        result = remove_reasoning_tags(text, tag_pairs)
        self.assertEqual(result, "No opening tag  Answer section")

    def test_no_closing_tag(self):
        text = "<think> Reasoning section. Answer section"
        tag_pairs = [("<think>", "</think>")]
        result = remove_reasoning_tags(text, tag_pairs)
        self.assertEqual(result, "<think> Reasoning section. Answer section")


class TestUnfinishedReasoning(unittest.TestCase):
    tag_pairs = [("<think>", "</think>")]

    def test_unclosed_block_is_unfinished(self):
        self.assertTrue(has_unfinished_reasoning("<think> The answer is B because", self.tag_pairs))

    def test_closed_block_is_finished(self):
        self.assertFalse(has_unfinished_reasoning("<think> Reasoning </think> B", self.tag_pairs))

    def test_no_tags_is_finished(self):
        self.assertFalse(has_unfinished_reasoning("B", self.tag_pairs))

    def test_second_block_left_open_is_unfinished(self):
        self.assertTrue(has_unfinished_reasoning("<think>a</think> C <think> on reflection", self.tag_pairs))

    def test_remove_unfinished_reasoning_drops_the_open_block(self):
        self.assertEqual(remove_unfinished_reasoning("<think> The answer is B because", self.tag_pairs), "")
        self.assertEqual(
            remove_unfinished_reasoning("<think>a</think> C <think> on reflection", self.tag_pairs), " C "
        )

    def test_remove_unfinished_reasoning_matches_remove_reasoning_tags_when_closed(self):
        text = "<think> Reasoning </think> Interlude <think> More </think> Answer"
        self.assertEqual(
            remove_unfinished_reasoning(text, self.tag_pairs), remove_reasoning_tags(text, self.tag_pairs)
        )

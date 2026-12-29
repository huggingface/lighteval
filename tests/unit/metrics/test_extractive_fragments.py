from lighteval.metrics.imports.data_stats_utils import Fragments


def test_longest_fragment_can_start_inside_a_shorter_match():
    fragments = Fragments("very very good", "very very very good")

    assert fragments.overlaps() == [Fragments.Match(0, 1, 3)]
    assert fragments.density() == 3
    assert fragments.coverage() == 1


def test_longest_fragment_after_an_unmatched_word():
    fragments = Fragments("new a b a c", "a b a b a c")

    assert fragments.overlaps() == [Fragments.Match(1, 2, 4)]
    assert fragments.density() == 16 / 5
    assert fragments.coverage() == 4 / 5


def test_tied_fragments_keep_the_first_source_position():
    fragments = Fragments("very good", "very good very good")

    assert fragments.overlaps() == [Fragments.Match(0, 0, 2)]

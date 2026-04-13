"""데이터셋 테스트."""

from agent_colosseum.benchmark.datasets import load_dataset, list_datasets


def test_list_datasets():
    names = list_datasets()
    assert "arithmetic" in names
    assert "reasoning" in names
    assert "factual" in names
    assert "opinion" in names


def test_load_arithmetic():
    ds = load_dataset("arithmetic")
    assert len(ds) >= 5
    assert all(item.answer for item in ds.items)
    assert all(item.category == "arithmetic" for item in ds.items)


def test_load_reasoning():
    ds = load_dataset("reasoning")
    assert len(ds) >= 5
    assert all(item.answer for item in ds.items)


def test_load_opinion():
    ds = load_dataset("opinion")
    assert len(ds) >= 3
    # opinion은 정답 없음
    assert all(item.answer == "" for item in ds.items)


def test_unknown_dataset():
    try:
        load_dataset("nonexistent")
        assert False, "Should have raised KeyError"
    except KeyError:
        pass

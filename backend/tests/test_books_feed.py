"""Books come from Open Library, not from the model's memory of them."""
import pytest

from app.capabilities.feeds import _book_title, _books, _closest


@pytest.mark.parametrize("said, title", [
    ("when was dune published", "dune"),
    ("who wrote project hail mary", "project hail mary"),
    ("what year did the hobbit come out", "the hobbit"),
    ("who is the author of the midnight library", "the midnight library"),
    ("how many pages is war and peace", "war and peace"),
    ("how long is infinite jest", "infinite jest"),
    ("publication year for the name of the wind", "the name of the wind"),
    ("author of normal people", "normal people"),
])
def test_the_title_is_what_is_left_when_the_asking_words_come_off(said, title):
    assert _book_title(said) == title


def test_a_question_with_no_title_in_it_asks_for_nothing():
    assert _book_title("") == ""
    assert _book_title("who wrote") == ""


def test_the_book_they_meant_beats_the_one_the_search_put_first():
    """Asked for "the alchemist", Open Library offers Ben Jonson's play of 1612 ahead of
    Coelho's novel. An exact title wins, and among exact titles the edition count decides."""
    docs = [
        {"title": "The Alchemist, 1612", "author_name": ["Ben Jonson"], "first_publish_year": 1612,
         "edition_count": 120},
        {"title": "The Alchemist", "author_name": ["Paulo Coelho"], "first_publish_year": 1988,
         "edition_count": 430},
    ]
    assert _closest("the alchemist", docs)["author_name"] == ["Paulo Coelho"]


def test_a_record_with_neither_author_nor_year_is_no_use():
    assert _closest("whatever", [{"title": "Whatever", "edition_count": 9}]) is None
    assert _closest("whatever", []) is None


@pytest.mark.asyncio
async def test_the_year_is_attributed_rather_than_asserted():
    """Open Library had eight of ten well-known publication years right, and dated two
    translated works to a translation. A year that might be wrong is worth saying with its
    source attached; it is not worth stating as a fact."""
    async def pretend(url, headers=None):
        assert "openlibrary.org" in url and "war%20and%20peace" in url
        return {"docs": [{"title": "War and Peace", "author_name": ["Leo Tolstoy"],
                          "first_publish_year": 1845, "number_of_pages_median": 696,
                          "edition_count": 900}]}
    answer = await _books({"said": "how many pages is war and peace", "focus": "length"}, pretend)
    assert "by Leo Tolstoy" in answer.answer
    assert "according to Open Library" in answer.answer
    assert "696 pages" in answer.answer
    assert answer.provider == "open-library" and "openlibrary.org" in answer.url


@pytest.mark.asyncio
async def test_a_search_that_finds_nothing_lets_the_web_lookup_take_over():
    async def empty(url, headers=None):
        return {"docs": []}
    assert await _books({"said": "when was zzzqqq published"}, empty) is None

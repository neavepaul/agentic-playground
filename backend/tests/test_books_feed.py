"""Books and films come from Open Library and OMDb, not from the model's memory of them."""
import pytest

from app.capabilities.feeds import _book_title, _books, _closest, _film_title, _films, source_for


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


# ── films ───────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("said, title", [
    # The question that started all of this. The first pattern needed the apostrophe in
    # "what's" and handed OMDb the title "whats the".
    ("whats the rating of how to train your dragon 2 on imdb", "how to train your dragon 2"),
    ("what's the rating of how to train your dragon 2 on imdb", "how to train your dragon 2"),
    ("imdb rating for dune part two", "dune part two"),
    ("rating of inception", "inception"),
    ("what is the rating of oppenheimer", "oppenheimer"),
    ("when was fast and furious 7 released", "fast and furious 7"),
    ("interstellar", "interstellar"),
])
def test_the_film_title_survives_however_the_question_is_put(said, title):
    assert _film_title(said) == title


@pytest.mark.asyncio
async def test_a_rating_comes_back_with_somewhere_it_came_from():
    async def pretend(url, headers=None):
        assert "omdbapi.com" in url and "apikey=" in url
        return {"Response": "True", "Title": "How to Train Your Dragon 2", "Year": "2014",
                "imdbRating": "7.8", "imdbVotes": "357,000", "imdbID": "tt1646971"}
    answer = await _films({"said": "whats the rating of how to train your dragon 2 on imdb"}, pretend, "k")
    assert "rated 7.8 out of 10 on IMDb" in answer.answer and "357,000 votes" in answer.answer
    assert answer.url == "https://www.imdb.com/title/tt1646971/" and answer.provider == "omdb"


@pytest.mark.asyncio
async def test_without_a_key_the_web_lookup_answers_instead():
    async def never(url, headers=None):
        raise AssertionError("OMDb must not be called without a key")
    assert await _films({"said": "rating of inception"}, never, "") is None
    assert source_for({"domain": "entertainment", "said": "rating of inception"}, omdb_key="") is None
    assert source_for({"domain": "entertainment", "said": "rating of inception"}, omdb_key="k") == "IMDb"


@pytest.mark.asyncio
async def test_a_film_omdb_does_not_know_is_not_invented():
    async def missing(url, headers=None):
        return {"Response": "False", "Error": "Movie not found!"}
    assert await _films({"said": "rating of zzzqqq"}, missing, "k") is None


@pytest.mark.asyncio
async def test_a_companion_piece_is_not_the_film_they_meant():
    """Asked about "fast and furious 7", OMDb offers "The Making of 'Fast and Furious 7'".
    Its rating is a real number about the wrong thing, which is the quiet kind of wrong."""
    async def making_of(url, headers=None):
        return {"Response": "True", "Title": "The Making of 'Fast and Furious 7'", "Year": "2015",
                "imdbRating": "7.4", "imdbVotes": "41", "imdbID": "tt4targ"}
    assert await _films({"said": "when was the fast and furious 7 movie released"}, making_of, "k") is None

    async def the_film(url, headers=None):
        return {"Response": "True", "Title": "Furious 7", "Year": "2015", "imdbRating": "7.1",
                "imdbVotes": "445,662", "imdbID": "tt2820852"}
    answer = await _films({"said": "rating of furious 7"}, the_film, "k")
    assert "Furious 7 (2015) is rated 7.1" in answer.answer

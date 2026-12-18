from app.repositories.chunk import idf


def test_rare_word_weighs_more_than_common():
    assert idf(100, 1) > idf(100, 50) > 0

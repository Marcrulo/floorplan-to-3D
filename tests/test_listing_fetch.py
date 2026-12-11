from floorplan.listing.fetch import Response, host, is_bot_check


def test_bot_check_detected():
    assert is_bot_check(Response("https://www.boligsiden.dk/x", 403, "text/html",
                                 b"<html><title>Just a moment...</title></html>"))
    assert is_bot_check(Response("https://www.boliga.dk/x", 403, "text/html",
                                 b'<script src="https://challenges.cloudflare.com/x.js"></script>'))


def test_normal_pages_are_not_bot_checks():
    assert not is_bot_check(Response("https://www.edc.dk/x", 200, "text/html", b"<title>Just a moment</title>"))
    assert not is_bot_check(Response("https://www.edc.dk/x", 404, "text/html", b"<title>Not found</title>"))


def test_text_decodes_utf8():
    assert Response("u", 200, "text/html", "Køkken".encode()).text == "Køkken"


def test_host():
    assert host("https://www.edc.dk/x") == "edc.dk"
    assert host("https://home.dk/salg/") == "home.dk"

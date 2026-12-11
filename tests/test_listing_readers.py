"""Reader tests on hand-written snippets that reproduce only the markup each reader relies on."""
from urllib.parse import parse_qs, urlparse

from floorplan.listing import PlanImage
from floorplan.listing.readers import (danbolig_plans, edc_largest, find_plans, nybolig_plans, realmaeglerne_plans,
                                       schemaorg_plans)

EDC = ('<script>window.__DATA__={"accommodationFloorPlan":{"floorSize":{"value":208.0},"layoutImage":['
       '{"@context":"https://schema.org","@type":"ImageObject","name":"","url":"https://billeder.edc.dk/edcmedia/a.jpg"},'
       '{"@context":"https://schema.org","@type":"ImageObject","name":"","url":"https://billeder.edc.dk/edcmedia/b.jpg"}]}}'
       '</script>')

LOKALBOLIG = ('<script type="application/ld+json">{"@type":"Residence","accommodationFloorPlan":['
              '{"@type":"FloorPlan","@id":"x#floorplan-1","name":"Plantegning",'
              '"layoutImage":"https://lokalbolig.io/e/1200w/https://portal.diakrit.com/1_2D_print.svg"},'
              '{"@type":"FloorPlan","@id":"x#floorplan-2","name":"Carport",'
              '"layoutImage":"https://lokalbolig.io/e/1200w/https://portal.diakrit.com/2_2D_print.svg"}]}</script>')

NYBOLIG = '''<div id="hero-slider-floorplan" data-category="floorplan" class="flexslider media-slider">
  <ul class="slides">
    <li data-class="floorplan"><img class="floorplan__drawing lazy"
      src="https://nybolig.mindworking.eu/api/mediaData/A/imageSize/Assets/inline/True?bgcolor=F0F0E6&amp;dpi=72&amp;w=2100"
      srcset="https://nybolig.mindworking.eu/api/mediaData/A/imageSize/Assets/inline/True?w=1000 500w" /></li>
    <li data-class="floorplan"><img class="floorplan__drawing lazy"
      src="https://nybolig.mindworking.eu/api/mediaData/B/imageSize/Assets/inline/True?bgcolor=F0F0E6&amp;dpi=72&amp;w=2100" /></li>
  </ul>
</div>
<div id="hero-slider-images"><ul class="slides"><li><img src="https://nybolig.mindworking.eu/photo.jpg" /></li></ul></div>'''

DANBOLIG = ('<o-property-floorplan property-id="1" headline="Plantegning" :floorplan2d="[&#xD;&#xA;  {&#xD;&#xA;'
            '    &quot;description&quot;: &quot;Stueplan&quot;,&#xD;&#xA;'
            '    &quot;url&quot;: &quot;https://danbolig.mindworking.eu/x?deviceid=1&quot;,&#xD;&#xA;'
            '    &quot;type&quot;: &quot;Plantegning&quot;&#xD;&#xA;  }&#xD;&#xA;]"></o-property-floorplan>')

REALMAEGLERNE = '''<!-- Plantegning (Floor Plan) Content -->
<div class="content-section blueprint-content">
  <div class="image-gallery" tabindex="-1">
    <img class="img-fluid" src="/na-real.png" data-src="https://mediaserver.prod.realequity.dk/images/a/6320252.jpg/xl" />
    <img class="img-fluid" src="/na-real.png" data-src="https://mediaserver.prod.realequity.dk/images/b/6320256.jpg/xl" />
  </div>
</div>
<!-- Kort (Map) Content -->
<div class="content-section map-content"><img data-src="https://mediaserver.prod.realequity.dk/images/c/map.jpg/xl" /></div>'''


def test_schemaorg_list_of_image_objects():
    plans = schemaorg_plans(EDC + EDC)  # pages often repeat their data
    assert plans == [PlanImage("https://billeder.edc.dk/edcmedia/a.jpg"), PlanImage("https://billeder.edc.dk/edcmedia/b.jpg")]


def test_schemaorg_plain_string_and_names():
    plans = schemaorg_plans(LOKALBOLIG)
    assert [p.caption for p in plans] == ["Plantegning", "Carport"]
    assert plans[0].url.endswith("1_2D_print.svg")


def test_nybolig_slider():
    plans = nybolig_plans(NYBOLIG)
    assert len(plans) == 2
    for p in plans:
        q = parse_qs(urlparse(p.url).query)
        assert q["w"] == ["3000"] and q["bgcolor"] == ["ffffff"] and q["dpi"] == ["72"]
    assert "/A/" in plans[0].url and "/B/" in plans[1].url


def test_danbolig_floorplan2d():
    assert danbolig_plans(DANBOLIG) == [PlanImage("https://danbolig.mindworking.eu/x?deviceid=1", "Stueplan")]


def test_realmaeglerne_blueprint_section():
    plans = realmaeglerne_plans(REALMAEGLERNE)
    assert [p.url for p in plans] == ["https://mediaserver.prod.realequity.dk/images/a/6320252.jpg/xl",
                                      "https://mediaserver.prod.realequity.dk/images/b/6320256.jpg/xl"]


def test_edc_largest():
    base = "https://billeder.edc.dk/edcmedia/2026/01-January/27/3a57"
    page = f'"{base}_Size100x67.jpg" "{base}_Size1920x1080.jpg" "{base}_Size620x414.jpg"'
    assert edc_largest(f"{base}.jpg", page) == f"{base}_Size1920x1080.jpg"
    assert edc_largest("https://billeder.edc.dk/edcmedia/other.jpg", page) == "https://billeder.edc.dk/edcmedia/other.jpg"


def test_find_plans_dispatch():
    assert len(find_plans("https://www.estate.dk/villa/8250/x/n1/n2", NYBOLIG)) == 2
    assert len(find_plans("https://danbolig.dk/bolig/x", DANBOLIG)) == 1
    assert len(find_plans("https://www.realmaeglerne.dk/bolig/x", REALMAEGLERNE)) == 2
    assert len(find_plans("https://home.dk/salg/x", LOKALBOLIG)) == 2
    assert len(find_plans("https://www.unknown-agent.dk/x", LOKALBOLIG)) == 2  # schema.org is tried everywhere
    assert find_plans("https://www.unknown-agent.dk/x", "<html></html>") == []


def test_find_plans_edc_uses_largest_size():
    page = EDC + '"https://billeder.edc.dk/edcmedia/a_Size1920x1080.jpg"'
    assert find_plans("https://www.edc.dk/alle-boliger/x", page)[0].url == "https://billeder.edc.dk/edcmedia/a_Size1920x1080.jpg"

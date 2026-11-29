from wazeomatic.report_manager import ADMIT_CONFIRMED, ADMIT_SENT, ReportConfig, ReportManager
from wazeomatic.schema import Detection, HAZARD_TYPES, HazardEvent
from wazeomatic.waze_reader import (WazeAlert, WazeAlerts, WazeScreen, classify_text, group_cards, parse_cards,
                                    parse_cards_and_unknown, parse_distance, parse_uiautomator_xml, takeover_age,
                                    takeover_card)


def test_distances():
    assert abs(parse_distance("Police · 0.3 mi") - 482.8) < 0.5
    assert abs(parse_distance("500 ft ahead") - 152.4) < 0.1
    assert parse_distance("1,2 km") == 1200.0
    assert parse_distance("200 m") == 200.0
    assert parse_distance("Reported 5 min ago") is None


def test_classify_known_wording():
    assert classify_text("Police reported ahead") == "POLICE"
    assert classify_text("Police on the other side") == "POLICE_OTHER_SIDE"
    assert classify_text("Crash reported") == "CRASH"
    assert classify_text("Car stopped on shoulder") == "HAZARD_SHOULDER_CAR_STOPPED"
    assert classify_text("Pothole") == "HAZARD_ON_ROAD_POTHOLE"
    assert classify_text("Heavy traffic") == "TRAFFIC_HEAVY"
    assert classify_text("Fog") == "WEATHER_FOG"
    assert classify_text("Right lane closed") == "BLOCKED_LANE_RIGHT"
    assert classify_text("Where to?") is None
    for _rx, key in __import__("wazeomatic.waze_reader", fromlist=["ALERT_PATTERNS"]).ALERT_PATTERNS:
        assert key in HAZARD_TYPES


def test_wording_seen_in_the_real_app():
    # phrases quoted in press reports of the real app (2024-2026), not only the mock: the alert banner and the
    # prompt that asks whether a report is still there
    assert classify_text("Car on shoulder reported ahead") == "HAZARD_SHOULDER_CAR_STOPPED"
    assert classify_text("Police reported ahead") == "POLICE"
    (a,) = parse_cards([["Police reported ahead", "0.3 mi", "Are they still there?", "Not there"]])
    assert (a.hazard_type, a.kind) == ("POLICE", "still_there")


def test_cards_need_alert_context():
    # a report-sheet tile named Police is not an alert; an alert card is
    cards = [["Police"], ["Police", "0.4 mi", "Reported 3 min ago"]]
    alerts = parse_cards(cards, now=10.0)
    assert len(alerts) == 1 and alerts[0].hazard_type == "POLICE"
    assert abs(alerts[0].distance_m - 643.7) < 1


def test_still_there_prompt_and_unknown_wording_kept():
    alerts = parse_cards([["Pothole", "Still there?", "Yes", "No"], ["Sinkhole reported", "200 ft"]], now=0)
    assert alerts[0].kind == "still_there" and alerts[0].hazard_type == "HAZARD_ON_ROAD_POTHOLE"
    assert alerts[1].hazard_type is None             # kept, so the log shows wording to add


def test_speedometer_is_not_an_alert():
    assert parse_cards([["35", "km/h"], ["0.5 mi", "Turn right"]], now=0) == []


def test_grouping_by_vertical_gap():
    nodes = [("Police", (0, 100, 300, 140)), ("0.4 mi", (0, 150, 200, 180)), ("Where to?", (0, 900, 400, 950))]
    assert group_cards(nodes) == [["Police", "0.4 mi"], ["Where to?"]]


XML = """<?xml version='1.0' encoding='UTF-8' standalone='yes' ?><hierarchy rotation="0">
<node index="0" text="" package="com.wazeomatic.mockwaze" bounds="[0,0][1280,2856]">
<node index="1" text="Police" package="com.wazeomatic.mockwaze" content-desc="" bounds="[100,300][600,360]"/>
<node index="2" text="0.3 mi" package="com.wazeomatic.mockwaze" content-desc="" bounds="[100,370][300,410]"/>
<node index="3" text="Reported 2 min ago" package="com.wazeomatic.mockwaze" content-desc="" bounds="[100,420][700,460]"/>
<node index="4" text="Where to?" package="com.wazeomatic.mockwaze" content-desc="" bounds="[100,2600][900,2700]"/>
</node>
<node index="0" text="Police" package="com.android.systemui" bounds="[0,0][10,10]"/>
</hierarchy>"""


def test_uiautomator_dump():
    screen = parse_uiautomator_xml("UI hierchary dumped to: /dev/tty" + XML, now=5.0)
    assert screen.package == "com.wazeomatic.mockwaze"
    assert [a.hazard_type for a in screen.alerts] == ["POLICE"]
    assert not screen.report_sheet_open


def test_report_sheet_suppresses_alerts():
    xml = XML.replace('text="Where to?"', 'text="What do you see?"')
    screen = parse_uiautomator_xml(xml, now=0)
    assert screen.report_sheet_open and screen.alerts == []


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_alerts_expire_and_cover_by_category():
    clk = Clock()
    w = WazeAlerts(ttl_s=60, max_distance_m=1000, clock=clk)
    new = w.update(WazeScreen(package="com.waze", alerts=[WazeAlert("TRAFFIC_HEAVY", "Heavy traffic · 0.5 mi", 800)]))
    assert len(new) == 1
    assert w.update(WazeScreen(package="com.waze", alerts=[WazeAlert("TRAFFIC_HEAVY", "Heavy traffic · 0.5 mi", 700)])) == []
    assert w.covering("TRAFFIC_STANDSTILL") is not None      # any traffic alert covers a traffic report
    assert w.covering("HAZARD_ON_ROAD_POTHOLE") is None
    clk.t = 61
    assert w.covering("TRAFFIC_HEAVY") is None


def test_far_alert_does_not_cover():
    w = WazeAlerts(max_distance_m=500, clock=Clock())
    w.update(WazeScreen(package="com.waze", alerts=[WazeAlert("POLICE", "Police · 2 mi", 3218)]))
    assert w.covering("POLICE") is None
    assert "Police" in w.summary()


def test_hazard_subtypes_do_not_cover_each_other():
    w = WazeAlerts(clock=Clock())
    w.update(WazeScreen(package="com.waze", alerts=[WazeAlert("HAZARD_ON_ROAD_POTHOLE", "Pothole · 300 ft", 91)]))
    assert w.covering("HAZARD_ON_ROAD_POTHOLE") is not None
    assert w.covering("HAZARD_ON_ROAD_CONSTRUCTION") is None


def test_manager_turns_known_report_into_confirmation():
    clk = Clock()
    w = WazeAlerts(clock=clk)
    w.update(WazeScreen(package="com.waze", alerts=[WazeAlert("POLICE", "Police · 0.2 mi", 320)]))
    m = ReportManager(ReportConfig(), clock=clk, waze=w)
    det = Detection("police_vehicle", 0.9, (0.6, 0.5, 0.1, 0.1), model="vehicle")
    events = []
    for i in range(5):
        clk.t = i * 0.1
        events += m.update([det], frame_index=i)
    assert events == []
    assert m.already_reported == 1 and m.confirmations[0]["waze"]["hazard_type"] == "POLICE"
    # no report went out, so a different hazard may still be sent straight away
    cone = Detection("cone", 0.9, (0.5, 0.5, 0.05, 0.1))
    for i in range(5, 9):
        clk.t = i * 0.1
        events += m.update([cone], frame_index=i)
    assert [e.hazard_type for e in events] == ["HAZARD_ON_ROAD_CONSTRUCTION"]


def test_manager_without_reader_reports():
    clk = Clock()
    m = ReportManager(ReportConfig(), clock=clk)
    det = Detection("police_vehicle", 0.9, (0.6, 0.5, 0.1, 0.1), model="vehicle")
    events = []
    for i in range(4):
        clk.t = i * 0.1
        events += m.update([det], frame_index=i)
    assert [e.hazard_type for e in events] == ["POLICE"]


def test_report_button_is_not_an_open_sheet():
    xml = XML.replace('text="Where to?"', 'text="Report button"')
    screen = parse_uiautomator_xml(xml, now=0)
    assert not screen.report_sheet_open and [a.hazard_type for a in screen.alerts] == ["POLICE"]
    for title in ("What do you see?", "Report a hazard", "Report police", "Report bad weather"):
        assert parse_uiautomator_xml(XML.replace('text="Where to?"', f'text="{title}"'), now=0).report_sheet_open


def test_full_screen_node_does_not_merge_cards():
    xml = XML.replace('<node index="0" text="" package="com.wazeomatic.mockwaze" bounds="[0,0][1280,2856]">',
                      '<node index="0" text="Map" package="com.wazeomatic.mockwaze" bounds="[0,0][1280,2856]">')
    xml = xml.replace('text="Where to?"', 'text="35 MPH"')
    alerts = parse_uiautomator_xml(xml, now=0).alerts
    assert len(alerts) == 1 and "MPH" not in alerts[0].text and "Map" not in alerts[0].text


def test_unknown_alert_wording_is_listed_not_used():
    from wazeomatic.waze_reader import parse_cards_and_unknown
    alerts, unknown = parse_cards_and_unknown([["Speed camera ahead", "0.2 mi"], ["0.5 mi", "Turn right"],
                                               ["Police", "0.4 mi"]], now=0)
    assert [a.hazard_type for a in alerts] == ["POLICE"]
    assert unknown == ["Speed camera ahead · 0.2 mi"]   # worded like an alert; the turn instruction is not


def test_unknown_cards_reach_the_screen():
    xml = XML.replace('text="Where to?"', 'text="Speed camera ahead"')
    screen = parse_uiautomator_xml(xml, now=0)
    assert screen.unknown == ["Speed camera ahead"] and [a.hazard_type for a in screen.alerts] == ["POLICE"]
    sheet = parse_uiautomator_xml(xml.replace('text="Police"', 'text="What do you see?"'), now=0)
    assert sheet.report_sheet_open and sheet.unknown == []


def _police_run(m, clk, start=0):
    det = Detection("police_vehicle", 0.9, (0.6, 0.5, 0.1, 0.1), model="vehicle")
    events = []
    for i in range(start, start + 5):
        clk.t += 0.1
        events += m.update([det], frame_index=i)
    return events


def test_skip_distance_is_a_setting():
    clk = Clock()
    w = WazeAlerts(clock=clk)
    w.update(WazeScreen(package="com.waze", alerts=[WazeAlert("POLICE", "Police · 0.5 mi", 805)]))
    near = ReportManager(ReportConfig(waze_skip_m=1000), clock=clk, waze=w)
    assert _police_run(near, clk) == [] and near.already_reported == 1
    strict = ReportManager(ReportConfig(waze_skip_m=500), clock=clk, waze=w)
    assert [e.hazard_type for e in _police_run(strict, clk)] == ["POLICE"] and strict.already_reported == 0


def test_skip_age_is_a_setting():
    clk = Clock()
    w = WazeAlerts(clock=clk)
    w.update(WazeScreen(package="com.waze", alerts=[WazeAlert("POLICE", "Police · 0.2 mi", 320)]))
    clk.t = 200.0                                        # the card left the screen over three minutes ago
    assert w.covering("POLICE") is None and w.summary() == ""
    long_memory = ReportManager(ReportConfig(waze_skip_s=300), clock=clk, waze=w)
    assert _police_run(long_memory, clk) == [] and long_memory.already_reported == 1
    default = ReportManager(ReportConfig(), clock=clk, waze=w)
    assert [e.hazard_type for e in _police_run(default, clk)] == ["POLICE"]


def test_still_there_prompt_covers_without_a_distance():
    clk = Clock()
    w = WazeAlerts(clock=clk)
    (a,) = parse_cards([["Police reported ahead", "Are they still there?", "Not there"]], now=0)
    w.update(WazeScreen(package="com.waze", alerts=[a]))
    m = ReportManager(ReportConfig(waze_skip_m=100), clock=clk, waze=w)
    assert _police_run(m, clk) == [] and m.confirmations[0]["waze"]["kind"] == "still_there"


def test_held_back_counts_by_reason():
    clk = Clock()
    w = WazeAlerts(clock=clk)
    w.update(WazeScreen(package="com.waze", alerts=[WazeAlert("POLICE", "Police · 0.2 mi", 320)]))
    m = ReportManager(ReportConfig(), clock=clk, waze=w)
    cone = Detection("cone", 0.9, (0.5, 0.5, 0.05, 0.1))
    pothole = Detection("pothole", 0.9, (0.5, 0.6, 0.05, 0.05))
    events = _police_run(m, clk)
    for i in range(10, 14):
        clk.t += 0.1
        events += m.update([cone], frame_index=i)
    for i in range(14, 18):                              # qualifies inside the cone's global cooldown
        clk.t += 0.1
        events += m.update([pothole], frame_index=i)
    assert [e.hazard_type for e in events] == ["HAZARD_ON_ROAD_CONSTRUCTION"]
    assert m.held_back_by_reason == {"cooldown": 1, "waze": 1}


def _pin(x, y, fill="yellow", kind="hazard", icon="dark"):
    from wazeomatic.waze_vision import Pin
    return Pin(x, y, 46, fill, (24, 255, 255), kind, 1.0, {"icon": icon} if icon else {})


def test_pins_are_new_only_when_not_in_the_last_screenshot():
    # twin of pinsAreNewOnlyWhenNotInTheLastScreenshot
    clk = Clock()
    clk.t = 5.0
    w = WazeAlerts(clock=clk)
    a = _pin(300, 900)
    assert w.update_pins([a], 1080) == [a] and w.pins_seen_at == 5.0
    moved = _pin(400, 950)                     # the map moved 112 px, within 15 % of the short side: the same pin
    other = _pin(400, 950, fill="orange", kind="closure", icon=None)
    far = _pin(400, 1400)                      # 450 px further down: another pin
    assert w.update_pins([moved, other, far], 1080) == [other, far]
    assert w.update_pins([], 1080) == []
    assert w.update_pins([far], 1080) == [far]  # only the last screenshot counts


def test_pins_cover_only_when_asked_and_mapped():
    # twin of pinsCoverOnlyWhenAskedAndMapped
    clk = Clock()
    w = WazeAlerts(clock=clk, pin_keys={"police": "POLICE"})
    w.update_pins([_pin(300, 900, fill="blue", kind="police", icon=None), _pin(700, 900)], 1080)
    assert w.covering("POLICE") is None                                  # pins only when asked
    a = w.covering("POLICE_OTHER_SIDE", pins=True)
    assert (a.hazard_type, a.text, a.distance_m, a.kind) == ("POLICE", "map pin: police", None, "pin")
    assert w.covering("HAZARD_ON_ROAD_POTHOLE", pins=True) is None       # a hazard pin names no hazard
    clk.t = 121.0
    assert w.covering("POLICE", pins=True) is None                       # older than the skip window
    closure = WazeAlerts(clock=clk)
    closure.update_pins([_pin(500, 1400, fill="orange", kind="closure", icon=None)], 1080)
    assert all(closure.covering(k, pins=True) is None for k in HAZARD_TYPES)   # a closure is no hazard


def test_pin_skip_is_a_setting():
    # twin of pinSkipIsASetting
    clk = Clock()
    w = WazeAlerts(clock=clk, pin_keys={"police": "POLICE"})
    w.update_pins([_pin(300, 900, fill="blue", kind="police", icon=None)], 1080)
    off = ReportManager(ReportConfig(), clock=clk, waze=w)
    assert [e.hazard_type for e in _police_run(off, clk)] == ["POLICE"]
    on = ReportManager(ReportConfig(waze_pin_skip=True), clock=clk, waze=w)
    assert _police_run(on, clk) == [] and on.confirmations[0]["waze"]["kind"] == "pin"


# The panel real Waze opens for an alert (a pin tapped on the map, and likely the popup while driving): its texts
# carry com.waze:id/genTakeOver* ids. Street, age and reporter here are invented. No Line4 node when line4 is None.
def _takeover_xml(line1, line4, dist="0.4 mi away", street="Sample St", user="2 days ago by Tester"):
    def node(rid, text, top):
        return (f'<node index="0" text="{text}" resource-id="com.waze:id/{rid}" class="android.widget.TextView" '
                f'package="com.waze" content-desc="" bounds="[60,{top}][1000,{top + 50}]" />')
    rows = ([] if line4 is None else [node("genTakeOverLine4", line4, 1700)]) + [
            node("genTakeOverLine1", line1, 1500),
            node("genTakeOverLine2", dist, 1560), node("genTakeOverLine3", street, 1620),
            node("genTakeOverUser", user, 1800),
            node("genTakeOverRight1ButtonText", "12", 1500), node("genTakeOverRight3ButtonText", "Not there", 1900),
            node("navBarEta", "1:05 h", 200)]
    return ('<?xml version="1.0" encoding="UTF-8"?><hierarchy rotation="0"><node index="0" text="" '
            'package="com.waze" bounds="[0,0][1080,2400]">' + "".join(rows) + "</node></hierarchy>")


def test_takeover_card_orders_lines_and_drops_buttons():
    nodes = [("com.waze:id/genTakeOverLine4", "Pothole Detected"), ("com.waze:id/genTakeOverLine1", "Pothole"),
             ("com.waze:id/genTakeOverRight3ButtonText", "Not there"), ("com.waze:id/genTakeOverLine2", "1 mi away")]
    assert takeover_card(nodes) == ["Pothole", "1 mi away", "Pothole Detected"]
    # the street (Line3) and the reporter's name are left out, the age is kept
    nodes += [("com.waze:id/genTakeOverLine3", "Sample St"), ("com.waze:id/genTakeOverUser", "2 days ago by Tester"),
              ("com.waze:id/genTakeOverHazardIcon", "Pothole icon")]
    assert takeover_card(nodes) == ["Pothole", "1 mi away", "Pothole Detected", "2 days ago"]


def test_takeover_age_drops_the_reporter():
    # twin of takeoverAgeDropsTheReporter
    assert takeover_age("2 days ago by Tester") == "2 days ago"
    assert takeover_age("Reported 5 min ago BY A. Driver") == "Reported 5 min ago"
    assert takeover_age("1 hour ago by\nTester") == "1 hour ago"
    assert takeover_age("2 days ago by Bobby") == "2 days ago"
    assert takeover_age("3 min ago") == "3 min ago"
    assert takeover_age("by Tester") == ""


def test_takeover_panel_of_real_waze_is_one_alert():
    screen = parse_uiautomator_xml(_takeover_xml("Pothole", "Pothole Detected"), now=0)
    assert [a.hazard_type for a in screen.alerts] == ["HAZARD_ON_ROAD_POTHOLE"]
    assert abs(screen.alerts[0].distance_m - 643.7) < 1
    assert screen.alerts[0].text == "Pothole · 0.4 mi away · Pothole Detected · 2 days ago"
    assert screen.unknown == []


def test_street_and_reporter_name_never_set_the_type_or_reach_the_log():
    # twin of streetAndReporterNameNeverSetTheTypeOrReachTheLog: a street named "Police Plaza" is no police alert,
    # and a reporter named like a crash is no crash; neither is in the text that is logged
    unknown = parse_uiautomator_xml(_takeover_xml("Speed camera", None, street="Police Plaza",
                                                  user="2 days ago by Crash Tester"), now=0)
    assert unknown.alerts == []
    assert unknown.unknown == ["Speed camera · 0.4 mi away · 2 days ago"]
    hazard = parse_uiautomator_xml(_takeover_xml("Hazard", "Object on road", street="Police Plaza",
                                                 user="1 hour ago by Crash Tester"), now=0)
    assert [(a.hazard_type, a.text) for a in hazard.alerts] == [
        ("HAZARD_ON_ROAD_OBJECT", "Hazard · 0.4 mi away · Object on road · 1 hour ago")]


def test_closure_card_is_not_a_hazard():
    screen = parse_uiautomator_xml(_takeover_xml("Closed turn", "Construction - Please report when open"), now=0)
    assert screen.alerts == [] and screen.unknown == []


def test_blocked_lane_cards_are_not_closures():
    # twin of blockedLaneCardsAreNotClosures: "Left lane closed" is a Blocked lane report, which the app makes
    for side in ("Left", "Center", "Right"):
        (a,) = parse_cards([[f"{side} lane closed", "0.3 mi", "Reported 2 min ago"]], now=0)
        assert a.hazard_type == f"BLOCKED_LANE_{side.upper()}"
    for title in ("Closed turn", "Road closed", "Street closed", "Turn closed", "Closure"):
        assert parse_cards_and_unknown([[title, "0.3 mi", "Reported 2 min ago"]], now=0) == ([], []), title


def test_a_lane_card_confirms_the_blocked_lane_report():
    # twin of aLaneCardConfirmsTheBlockedLaneReport: the card on screen holds back the same report from the Pi
    clk = Clock()
    screen = parse_uiautomator_xml(XML.replace('text="Police"', 'text="Left lane closed"', 1), now=0)
    assert [a.hazard_type for a in screen.alerts] == ["BLOCKED_LANE_LEFT"]
    w = WazeAlerts(clock=clk)
    w.update(screen)
    m = ReportManager(ReportConfig(), clock=clk, waze=w)
    assert m.admit(HazardEvent("BLOCKED_LANE_LEFT", 0.9, source="pi")) == ADMIT_CONFIRMED
    assert m.confirmations[0]["waze"]["hazard_type"] == "BLOCKED_LANE_LEFT"
    assert ReportManager(ReportConfig(), clock=clk).admit(HazardEvent("BLOCKED_LANE_LEFT", 0.9)) == ADMIT_SENT

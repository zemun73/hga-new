"""The short event form the fine-tuned Nano model will read."""

from custom_components.home_generative_agent.hga_new.nano.tiny import decode, encode


def test_line_carries_memory_and_severity() -> None:
    line = encode(
        {
            "event": "above_limit",
            "topic": "air",
            "value": 184,
            "limit": 35,
            "times": 4,
            "user": "important",
        }
    )
    assert line == "above_limit air level=extreme times=many user=important ->"


def test_only_known_answers_are_accepted() -> None:
    assert decode(" task air_quality\n") == ("task", "air_quality")
    assert decode(" note") == ("note", "none")
    assert decode("turn everything off") is None


def test_no_names_of_this_house_reach_the_model() -> None:
    event = {"event": "left_on", "topic": "light", "minutes": 70}
    named = {**event, "entity": "light.new_room", "area": "Ostava"}
    assert encode(named) == encode(event)

"""Functions that scenario files in the tests refer to by name (`module:function`); tests/ is on sys.path."""
import json

from murmind.agents import Decision

SCENARIO_IMAGES = []  # images per request seen by `image_model`


def keep_rule(a, ev, obs):
    return Decision()


def image_model(request):
    SCENARIO_IMAGES.append(len(request.images or []))
    return json.dumps({"skill_calls": [{"skill": "flock", "args": {}}]})

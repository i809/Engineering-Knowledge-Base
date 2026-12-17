"""Cost guard for the Modal GPU service: it must scale to zero quickly and never stay warm.

modal_app/models_service.py imports `modal`, so read its decorator with the AST instead.
"""

import ast
from pathlib import Path

SOURCE = Path("modal_app/models_service.py")
MAX_IDLE_SECONDS = 180


def cls_options() -> dict:
    tree = ast.parse(SOURCE.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "Models":
            for deco in node.decorator_list:
                if isinstance(deco, ast.Call) and getattr(deco.func, "attr", "") == "cls":
                    return {kw.arg: ast.literal_eval(kw.value) for kw in deco.keywords
                            if isinstance(kw.value, ast.Constant)}
    raise AssertionError("Models class with @app.cls(...) not found")


def test_an_idle_gpu_container_is_shut_down_within_three_minutes():
    assert cls_options()["scaledown_window"] <= MAX_IDLE_SECONDS


def test_no_container_is_kept_warm_and_only_one_can_run():
    options = cls_options()
    assert options.get("min_containers", 0) == 0
    assert options.get("keep_warm", 0) == 0
    assert options["max_containers"] == 1

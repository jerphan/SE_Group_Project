import os
import sys
import json
import unittest
from tempfile import TemporaryDirectory

# Add the directory containing this file to sys.path so we can import app.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import app


class TestAppLogic(unittest.TestCase):
    def test_load_nonexistent_file_returns_empty(self):
        with TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "nonexistent.json")
            result = app.load_json_list(path)
            self.assertEqual(result, [], f"Expected empty list for missing file {path}")

    def test_load_invalid_json_returns_empty(self):
        with TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "bad.json")
            # Write invalid JSON
            with open(path, "w", encoding="utf-8") as fp:
                fp.write("{ bad json }")
            result = app.load_json_list(path)
            self.assertEqual(result, [], f"Expected empty list for invalid JSON in {path}")

    def test_save_and_load_json_list(self):
        data = [{"a": 1}, {"b": 2}]
        with TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "data.json")
            app.save_json_list(path, data)
            # Verify file content is pretty printed
            with open(path, encoding="utf-8") as fp:
                raw = fp.read()
            self.assertIn('"a": 1', raw)
            loaded = app.load_json_list(path)
            self.assertEqual(loaded, data)

    def test_create_meal_plan_defaults_restrictions(self):
        plan = app.create_meal_plan("Test Plan", 2000, 100, 250, 30, 70)
        expected_keys = {"name", "calories", "protein", "carbs",
                         "fiber", "fat", "restrictions"}
        self.assertSetEqual(set(plan.keys()), expected_keys)
        self.assertIsInstance(plan["restrictions"], list)
        self.assertEqual(plan["restrictions"], [])

    def test_create_meal_plan_with_restrictions(self):
        restrictions = ["vegan", "gluten-free"]
        plan = app.create_meal_plan("Plan2", 1800, 90, 200, 25, 60,
                                    restrictions=restrictions)
        self.assertEqual(plan["restrictions"], restrictions)

    def test_save_meal_plan_appends_to_existing(self):
        initial = [app.create_meal_plan("Old Plan", 1500, 80, 180, 20, 50)]
        new_plan = app.create_meal_plan("New Plan", 2000, 100, 250, 30, 70)
        with TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "meal_plans.json")
            # Save initial list
            app.save_json_list(path, initial)
            # Append new plan
            app.save_meal_plan(new_plan, path=path)
            loaded = app.load_json_list(path)
            self.assertEqual(len(loaded), 2)
            names = [p["name"] for p in loaded]
            self.assertIn("Old Plan", names)
            self.assertIn("New Plan", names)

    def test_get_meal_plans_reads_correctly(self):
        plans = [
            app.create_meal_plan("Plan A", 1500, 80, 180, 20, 50),
            app.create_meal_plan("Plan B", 2000, 100, 250, 30, 70)
        ]
        with TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "meal_plans.json")
            app.save_json_list(path, plans)
            loaded = app.get_meal_plans(path=path)
            self.assertEqual(loaded, plans)

    def test_format_meal_plan_contains_expected_fields(self):
        plan = {
            "name": "Balanced Diet",
            "calories": 2200,
            "protein": 110,
            "carbs": 260,
            "fiber": 35,
            "fat": 80,
            "restrictions": ["vegetarian"]
        }
        formatted = app.format_meal_plan(plan)
        self.assertIn("Balanced Diet", formatted)
        self.assertIn("2200", formatted)
        self.assertIn("110 g", formatted)   # protein
        self.assertIn("260 g", formatted)   # carbs
        self.assertIn("35 g", formatted)    # fiber
        self.assertIn("80 g", formatted)    # fat
        self.assertIn("vegetarian", formatted)
        self.assertNotIn("(no restrictions)", formatted)

        # Test with empty restrictions list
        plan["restrictions"] = []
        formatted2 = app.format_meal_plan(plan)
        self.assertIn("None", formatted2)

    def test_create_grocery_list_initializes_empty_items(self):
        glist

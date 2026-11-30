"""Meal plan and grocery list command-line application (AI-generated)."""

import json
import os

MEAL_PLANS_FILE = "meal_plans.json"
GROCERY_LISTS_FILE = "grocery_lists.json"


def load_json_list(path):
    """Return the list stored in the JSON file at path.
    Return [] if the file does not exist or contains invalid JSON."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def save_json_list(path, items):
    """Write the list `items` to the JSON file at `path` with indent=2."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2)


def create_meal_plan(name, calories, protein, carbs, fiber, fat, restrictions=None):
    """Return a dict representing a meal plan."""
    if restrictions is None:
        restrictions = []
    return {
        "name": name,
        "calories": calories,
        "protein": protein,
        "carbs": carbs,
        "fiber": fiber,
        "fat": fat,
        "restrictions": restrictions,
    }


def save_meal_plan(plan, path=MEAL_PLANS_FILE):
    """Append the plan dict to the list saved at `path`."""
    plans = load_json_list(path)
    plans.append(plan)
    save_json_list(path, plans)


def get_meal_plans(path=MEAL_PLANS_FILE):
    """Return the list of saved meal plans."""
    return load_json_list(path)


def format_meal_plan(plan):
    """Return a multi-line string describing a meal plan dict."""
    restrictions = (
        ", ".join(plan["restrictions"]) if plan.get("restrictions") else "None"
    )
    return (
        f"Meal Plan: {plan['name']}\n"
        f"Daily Calories: {plan['calories']}\n"
        f"Protein: {plan['protein']} g\n"
        f"Carbs: {plan['carbs']} g\n"
        f"Fiber: {plan['fiber']} g\n"
        f"Fat: {plan['fat']} g\n"
        f"Dietary Restrictions: {restrictions}"
    )


def create_grocery_list(name):
    """Create a new grocery list dictionary with the given name and an empty item list."""
    return {"name": name, "items": []}


def add_grocery_item(grocery_list, item):
    """
    Add an item to the grocery list after stripping whitespace.
    
    Returns True if the item was added; False if it is empty or only contains
    whitespace (in which case nothing is appended).
    """
    cleaned = item.strip()
    if not cleaned:
        return False
    grocery_list["items"].append(cleaned)
    return True


def save_grocery_list(grocery_list, path=GROCERY_LISTS_FILE):
    """Append the given grocery list to the JSON file at `path`."""
    existing_lists = load_json_list(path)  # type: ignore[arg-type]
    if not isinstance(existing_lists, list):
        existing_lists = []
    existing_lists.append(grocery_list)
    save_json_list(path, existing_lists)


def get_grocery_lists(path=GROCERY_LISTS_FILE):
    """Return the list of grocery lists stored in `path`."""
    return load_json_list(path)


def format_grocery_list(grocery_list):
    """
    Return a multi-line string representation of a grocery list.
    
    The first line contains the list name. Subsequent lines enumerate each
    item, or display '(no items)' if the list is empty.
    """
    lines = [f"List: {grocery_list.get('name', 'Unnamed')}"]
    items = grocery_list.get("items", [])
    if items:
        for idx, itm in enumerate(items, start=1):
            lines.append(f"{idx}. {itm}")
    else:
        lines.append("(no items)")
    return "\n".join(lines)


def prompt_number(prompt):
    """Repeatedly ask the user for a non‑negative whole number."""
    while True:
        try:
            value = input(prompt)
            num = int(value)
            if num >= 0:
                return num
        except ValueError:
            pass
        print("Please enter a non-negative whole number.")


def create_meal_plan_menu():
    """Interactive menu for creating meal plans."""
    while True:
        name = input("Enter meal plan name: ").strip()
        calories = prompt_number("Daily calories: ")
        protein = prompt_number("Protein (g): ")
        carbs = prompt_number("Carbs (g): ")
        fiber = prompt_number("Fiber (g): ")
        fat = prompt_number("Fat (g): ")

        restrictions_input = input(
            "Dietary restrictions (comma‑separated, leave blank for none): "
        ).strip()
        if restrictions_input:
            restrictions = [r.strip() for r in restrictions_input.split(",") if r.strip()]
        else:
            restrictions = []

        plan = create_meal_plan(name, calories, protein, carbs, fiber, fat, restrictions)
        save_meal_plan(plan)

        print(f"Meal plan '{name}' saved.\n")

        # Sub‑menu to continue or return
        while True:
            choice = input(
                "1. Create another meal plan\n"
                "2. Return to main menu\n"
                "Choose an option: "
            ).strip()
            if choice == "2":
                return
            elif choice == "1":
                break
            else:
                print("Invalid selection.")


def view_meal_plans_menu():
    """Interactive menu for viewing saved meal plans."""
    plans = get_meal_plans()
    if not plans:
        print("No saved meal plans.")
    else:
        for plan in plans:
            print(format_meal_plan(plan))
            print()  # Blank line between plans
    input("\nPress Enter to return to the main menu...")


def create_grocery_list_menu():
    """Interactive menu to create a grocery list."""
    name = input("Enter grocery list name: ").strip()
    if not name:
        print("List name cannot be empty.")
        return

    grocery_list = create_grocery_list(name)

    while True:
        item = input(
            "Add an item (or type 'done' to finish): "
        ).strip()
        if item.lower() == "done":
            break
        add_grocery_item(grocery_list, item)

    save_grocery_list(grocery_list)
    print(f"Grocery list '{name}' saved.")


def view_grocery_lists_menu():
    """Interactive menu to display all grocery lists."""
    lists = get_grocery_lists()
    if not lists:
        print("No saved grocery lists.")
    else:
        for glist in lists:
            formatted = format_grocery_list(glist)
            print(formatted)
            print()  # Blank line between lists

    input("Press Enter to return to main menu.")


def main():
    """
    Main application loop.
    
    Displays the primary menu and dispatches user selections to the appropriate
    submenu functions. Continues looping until the user chooses to quit.
    """
    while True:
        print("\nMain Menu")
        print("1. Create a meal plan")
        print("2. View saved meal plans")
        print("3. Create a grocery list")
        print("4. View saved grocery lists")
        print("5. Quit the application")

        choice = input("Enter your choice (1-5): ").strip()

        if choice == "1":
            create_meal_plan_menu()
        elif choice == "2":
            view_meal_plans_menu()
        elif choice == "3":
            create_grocery_list_menu()
        elif choice == "4":
            view_grocery_lists_menu()
        elif choice == "5":
            print("Goodbye!")
            return
        else:
            print("Invalid option. Please enter a number between 1 and 5.")

if __name__ == "__main__":
    main()

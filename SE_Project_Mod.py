"""
SE_Project_AutoGen_0_7_5_v2.py - AutoGen 0.7.5 version (small-model friendly)

This program uses Ollama and AutoGen AgentChat to:
1. Generate use cases and a use-case diagram.
2. Generate use-case specifications.
3. Generate a class diagram.
4. Generate sequence diagrams.
5. Review the design artifacts.
6. Generate and test a Python CLI application.

WHY THIS VERSION EXISTS
-----------------------
Small models such as llama3.2:3b are unreliable at multi-step tool calling.
In the original version the model often wrote Python code that *pretended* to
call the save tools instead of calling them, so no files were created.

In this version the model never touches the file system. Each agent only
produces text (JSON or a code block). Python then validates that text, retries
with feedback if it is wrong, and saves the files itself. PlantUML sources are
built by Python from the validated JSON, so they are always syntactically
valid.

Install matching AutoGen packages with:
    python -m pip install --upgrade "autogen-agentchat==0.7.5" "autogen-core==0.7.5" "autogen-ext[ollama]==0.7.5"

Run:
    python SE_Project_AutoGen_0_7_5_v2.py

Optional environment variables:
    OLLAMA_MODEL    model name           (default: llama3.2:3b)
    OLLAMA_HOST     Ollama server URL    (default: http://localhost:11434)
    OLLAMA_NUM_CTX  context window size  (default: 8192)
    OLLAMA_NUM_PREDICT  max tokens per reply (default: 2048)
    CALL_TIMEOUT    seconds before a model call is abandoned (default: 600)
    FRESH=1         ignore saved outputs and redo every stage
                    (by default, finished stages are skipped on re-run)
    REVIEW_WITH_MODEL=1  also ask the model for a prose review in stage 5
    VERBOSE=1       print every raw model reply
"""

from __future__ import annotations

import ast
import asyncio
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.ollama import OllamaChatCompletionClient


# ---------------------------------------------------------------------
# FOLDERS, SETTINGS, AND APPLICATION REQUIREMENTS
# ---------------------------------------------------------------------

OUTPUTS_DIR = Path("outputs")
DIAGRAMS_DIR = OUTPUTS_DIR / "diagrams"
GENERATED_APP_DIR = OUTPUTS_DIR / "generated_app"

for folder in (OUTPUTS_DIR, DIAGRAMS_DIR, GENERATED_APP_DIR):
    folder.mkdir(parents=True, exist_ok=True)

MAX_ATTEMPTS = 3  # how many times a stage may retry after invalid model output
VERBOSE = os.getenv("VERBOSE", "0") == "1"
CALL_TIMEOUT = float(os.getenv("CALL_TIMEOUT", "600"))
RESUME = os.getenv("FRESH", "0") != "1"
REVIEW_WITH_MODEL = os.getenv("REVIEW_WITH_MODEL", "0") == "1"

APP_SUMMARY = """
An application that allows the user to create and save a meal plan that includes
daily goals for calories, protein (in grams), carbs (in grams), fiber (in grams),
and fat (in grams).

Each meal plan should also have an optional section for dietary restrictions
provided by the user.

The application should also allow the user to create and save a grocery list by
asking them to give the list a name, and then adding items to the list until the
user selects that they are done.

The application should be implemented using a command line interface, where the
main menu includes options to create a meal plan, view saved meal plans, create a
grocery list, view saved grocery lists, or quit.

For each option there should be a menu that allows the user to return to the
main menu. Keep the application simple.
""".strip()


# ---------------------------------------------------------------------
# OLLAMA MODEL CLIENT
# ---------------------------------------------------------------------

def build_model_client() -> OllamaChatCompletionClient:
    """
    Create the AutoGen 0.7.5 Ollama model client.

    Tool calling is NOT used in this version, so function_calling is False.
    num_ctx is raised because Ollama's default (2048 tokens) silently
    truncates long prompts, which small models handle badly. num_predict
    caps every reply so a model stuck in a repetition loop cannot generate
    forever and hog the CPU/GPU.
    """
    model_name = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
    ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    num_ctx = int(os.getenv("OLLAMA_NUM_CTX", "8192"))
    num_predict = int(os.getenv("OLLAMA_NUM_PREDICT", "2048"))

    return OllamaChatCompletionClient(
        model=model_name,
        host=ollama_host,
        options={
            "num_ctx": num_ctx,
            "num_predict": num_predict,
            "temperature": 0.2,
            "repeat_penalty": 1.15,
        },
        model_info={
            "vision": False,
            "function_calling": False,
            "json_output": False,
            "family": "unknown",
            "structured_output": False,
        },
    )


# ---------------------------------------------------------------------
# FILE SAVING (plain Python functions - the model never calls these)
# ---------------------------------------------------------------------

def save_json_output(filename: str, data: Any) -> Path:
    """Save data as pretty JSON in the outputs folder."""
    safe_name = Path(filename).name
    if not safe_name.lower().endswith(".json"):
        raise ValueError("Only .json files may be saved with this function.")
    target = OUTPUTS_DIR / safe_name
    target.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"  Saved JSON file: {target}")
    return target


def save_diagram_source(filename: str, diagram_code: str) -> Path:
    """Save PlantUML source in outputs/diagrams."""
    safe_name = Path(filename).name
    if not safe_name.lower().endswith(".puml"):
        raise ValueError("Only .puml diagram files may be saved.")
    target = DIAGRAMS_DIR / safe_name
    target.write_text(diagram_code.strip() + "\n", encoding="utf-8")
    print(f"  Saved PlantUML diagram: {target}")
    return target


def write_generated_file(filename: str, file_content: str) -> Path:
    """Save one of the two Python files generated for the application."""
    allowed = {"app.py", "test_scenarios.py"}
    safe_name = Path(filename).name
    if safe_name not in allowed:
        raise ValueError(f"Only these files may be generated: {sorted(allowed)}")
    target = GENERATED_APP_DIR / safe_name
    target.write_text(file_content.rstrip() + "\n", encoding="utf-8")
    print(f"  Saved generated Python file: {target}")
    return target


def read_json_output(filename: str) -> Any:
    path = OUTPUTS_DIR / filename
    if not path.exists():
        raise RuntimeError(f"Expected {path} to exist, but it does not.")
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------
# MODEL INTERACTION HELPERS
# ---------------------------------------------------------------------

def make_agent(model_client, name: str, system_message: str) -> AssistantAgent:
    """Create a tool-free agent. It only returns text."""
    return AssistantAgent(
        name=name,
        model_client=model_client,
        system_message=system_message,
    )


async def run_agent_task(agent: AssistantAgent, task: str):
    """agent.run with a timeout so a stuck model call cannot hang forever."""
    try:
        return await asyncio.wait_for(agent.run(task=task), timeout=CALL_TIMEOUT)
    except asyncio.TimeoutError:
        raise RuntimeError(
            f"Model call timed out after {CALL_TIMEOUT:.0f}s. The model may be "
            "looping or the machine is too slow; try a smaller OLLAMA_NUM_CTX, "
            "a faster model, or a larger CALL_TIMEOUT."
        ) from None


def last_text(result) -> str:
    """Return the text of the agent's final reply (ignores the user message)."""
    for message in reversed(result.messages):
        content = getattr(message, "content", None)
        if (
            getattr(message, "source", "") != "user"
            and isinstance(content, str)
            and content.strip()
        ):
            return content
    return ""


def debug_reply(label: str, reply: str) -> None:
    if VERBOSE:
        print(f"\n--- raw reply: {label} ---\n{reply}\n--- end ---")


def extract_json(text: str) -> dict:
    """Pull the first JSON object out of a model reply, even if fenced."""
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fenced:
        text = fenced.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("No JSON object found in the reply.")
    return json.loads(text[start:end + 1])


def extract_code(text: str) -> str:
    """Pull Python source out of a fenced code block (or use the whole reply)."""
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.S)
    if blocks:
        return max(blocks, key=len).strip()
    # Unterminated fence (the reply was cut off): drop the opening fence line.
    text = re.sub(r"^\s*```(?:python|py)?[ \t]*\n", "", text)
    return text.strip()


async def ask_json(
    agent: AssistantAgent,
    task: str,
    validate: Callable[[dict], Any],
    label: str,
    attempts: int = MAX_ATTEMPTS,
) -> Any:
    """
    Ask the agent for JSON, validate it, and retry with feedback on failure.
    The agent keeps its conversation history, so the feedback has context.
    """
    prompt = task
    last_error = "unknown error"

    for attempt in range(1, attempts + 1):
        result = await run_agent_task(agent, prompt)
        reply = last_text(result)
        debug_reply(label, reply)
        try:
            return validate(extract_json(reply))
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            last_error = str(exc)
            print(f"  [{label}] attempt {attempt}/{attempts} rejected: {last_error}")
            prompt = (
                f"Your previous reply was rejected: {last_error}\n"
                "Reply again with ONLY the corrected JSON object. "
                "No commentary and no explanation."
            )

    raise RuntimeError(
        f"{label}: no valid output after {attempts} attempts. "
        f"Last problem: {last_error}"
    )


async def ask_parsed(
    agent: AssistantAgent,
    task: str,
    parse: Callable[[str], Any],
    label: str,
    retry_hint: str,
    attempts: int = MAX_ATTEMPTS,
) -> Any:
    """
    Like ask_json, but for non-JSON formats. `parse` receives the raw reply
    text and raises ValueError if it is unusable.
    """
    prompt = task
    last_error = "unknown error"

    for attempt in range(1, attempts + 1):
        result = await run_agent_task(agent, prompt)
        reply = last_text(result)
        debug_reply(label, reply)
        try:
            return parse(reply)
        except ValueError as exc:
            last_error = str(exc)
            print(f"  [{label}] attempt {attempt}/{attempts} rejected: {last_error}")
            prompt = f"Your previous reply was rejected: {last_error}\n{retry_hint}"

    raise RuntimeError(
        f"{label}: no valid output after {attempts} attempts. "
        f"Last problem: {last_error}"
    )


async def ask_code(
    agent: AssistantAgent,
    task: str,
    validate: Callable[[str], None],
    label: str,
    attempts: int = MAX_ATTEMPTS,
) -> str:
    """Ask the agent for one Python file, check it, and retry with feedback."""
    prompt = task
    last_error = "unknown error"

    for attempt in range(1, attempts + 1):
        result = await run_agent_task(agent, prompt)
        reply = last_text(result)
        debug_reply(label, reply)
        code = extract_code(reply)
        try:
            ast.parse(code)  # must be syntactically valid Python
            validate(code)
            return code
        except (SyntaxError, ValueError) as exc:
            last_error = str(exc)
            print(f"  [{label}] attempt {attempt}/{attempts} rejected: {last_error}")
            prompt = (
                f"Your previous file was rejected: {last_error}\n"
                "Reply with ONE fenced python code block containing the complete "
                "corrected file. No commentary."
            )

    raise RuntimeError(
        f"{label}: no valid code after {attempts} attempts. "
        f"Last problem: {last_error}"
    )


# ---------------------------------------------------------------------
# SMALL FORMATTING HELPERS
# ---------------------------------------------------------------------

def safe_id(text: str) -> str:
    """Turn any text into a PlantUML-safe identifier."""
    ident = re.sub(r"\W+", "_", str(text)).strip("_")
    return ident or "X"


def clean_label(text: Any) -> str:
    """Collapse whitespace so a label fits on one PlantUML line."""
    return " ".join(str(text).split())


def as_str_list(value: Any) -> list[str]:
    """Convert a model-provided list (of strings or dicts) into clean strings."""
    if not isinstance(value, list):
        return []
    items: list[str] = []
    for item in value:
        if isinstance(item, dict):
            item = ": ".join(str(v) for v in item.values())
        text = clean_label(item)
        if text:
            items.append(text)
    return items


# ---------------------------------------------------------------------
# STAGE 1 - USE CASES AND USE CASE DIAGRAM
# ---------------------------------------------------------------------

def validate_use_cases(data: dict) -> dict:
    """Check 4-5 use cases and normalize ids to UC1, UC2, ..."""
    raw = data.get("use_cases")
    if not isinstance(raw, list) or not 4 <= len(raw) <= 5:
        found = len(raw) if isinstance(raw, list) else 0
        raise ValueError(f"Provide exactly 4 or 5 use cases; found {found}.")

    cleaned = []
    for index, uc in enumerate(raw, start=1):
        if not isinstance(uc, dict) or not str(uc.get("name", "")).strip():
            raise ValueError(f"Use case {index} needs a non-empty 'name'.")
        cleaned.append({
            "id": f"UC{index}",
            "name": clean_label(uc["name"]),
            "actor": clean_label(uc.get("actor") or "User"),
        })

    raw_actors = data.get("actors")
    actors = as_str_list(raw_actors) + [uc["actor"] for uc in cleaned]
    return {"actors": list(dict.fromkeys(actors)), "use_cases": cleaned}


def build_use_case_puml(data: dict) -> str:
    actor_ids = {name: safe_id(name) for name in data["actors"]}
    lines = ["@startuml", "left to right direction"]
    for name, ident in actor_ids.items():
        lines.append(f'actor "{name}" as {ident}')
    lines.append('rectangle "Meal Plan and Grocery List App" {')
    for uc in data["use_cases"]:
        lines.append(f'  usecase "{uc["name"]}" as {uc["id"]}')
    lines.append("}")
    for uc in data["use_cases"]:
        lines.append(f'{actor_ids[uc["actor"]]} --> {uc["id"]}')
    lines.append("@enduml")
    return "\n".join(lines)


async def create_use_cases(model_client) -> dict:
    print("\n=== STAGE 1: USE CASE DIAGRAM ===")

    agent = make_agent(
        model_client,
        "UseCaseAgent",
        "You are a software requirements engineer. Identify exactly 4 or 5 "
        "meaningful use cases for the application you are given. Reply with "
        "ONLY valid JSON and no commentary, shaped like this: "
        '{"actors": ["User"], "use_cases": '
        '[{"id": "UC1", "name": "Create a meal plan", "actor": "User"}]}',
    )

    data = await ask_json(
        agent,
        f"Identify the use cases for this application:\n\n{APP_SUMMARY}",
        validate_use_cases,
        "Use Case Agent",
    )

    save_json_output("use_cases.json", data)
    save_diagram_source("use_case_diagram.puml", build_use_case_puml(data))
    print(f"Use case count: {len(data['use_cases'])}")
    return data


# ---------------------------------------------------------------------
# STAGE 2 - USE CASE SPECIFICATIONS (one model call per use case)
# ---------------------------------------------------------------------

def validate_spec(data: dict) -> dict:
    spec = {
        "preconditions": as_str_list(data.get("preconditions")),
        "main_flow": as_str_list(data.get("main_flow")),
        "alternate_flows": as_str_list(data.get("alternate_flows")),
        "postconditions": as_str_list(data.get("postconditions")),
    }
    for key in ("preconditions", "main_flow", "postconditions"):
        if not spec[key]:
            raise ValueError(f"'{key}' must be a non-empty list of strings.")
    if len(spec["main_flow"]) < 2:
        raise ValueError("'main_flow' needs at least 2 steps.")
    return spec


async def create_use_case_specs(model_client, use_cases: dict) -> list[dict]:
    print("\n=== STAGE 2: USE CASE SPECIFICATIONS ===")

    specs: list[dict] = []
    for uc in use_cases["use_cases"]:
        print(f"Specifying {uc['id']}: {uc['name']}")

        agent = make_agent(
            model_client,
            "UseCaseSpecAgent",
            "You are a requirements analyst. Write a specification for ONE use "
            "case. Reply with ONLY valid JSON and no commentary, shaped like: "
            '{"preconditions": ["..."], "main_flow": ["Step 1", "Step 2"], '
            '"alternate_flows": ["..."], "postconditions": ["..."]}. '
            "Each value must be a list of plain strings.",
        )

        body = await ask_json(
            agent,
            "Application:\n"
            f"{APP_SUMMARY}\n\n"
            "Write the specification for this use case:\n"
            f"{json.dumps(uc)}",
            validate_spec,
            f"Spec {uc['id']}",
        )
        # Identity fields come from Python so they can never drift.
        specs.append({"id": uc["id"], "name": uc["name"], "actor": uc["actor"], **body})

    save_json_output("use_case_specs.json", {"use_case_specs": specs})
    return specs


# ---------------------------------------------------------------------
# STAGE 3 - CLASS DIAGRAM
# ---------------------------------------------------------------------

RELATION_ARROWS = {
    "association": "-->",
    "composition": "*--",
    "aggregation": "o--",
    "dependency": "..>",
}


def normalize_method(text: str) -> str:
    text = clean_label(text)
    return text if "(" in text else f"{text}()"


def validate_class_model(data: dict) -> dict:
    raw_classes = data.get("classes")
    if not isinstance(raw_classes, list) or not 2 <= len(raw_classes) <= 10:
        raise ValueError("'classes' must be a list of 2 to 10 classes.")

    classes = []
    for item in raw_classes:
        if not isinstance(item, dict):
            raise ValueError("Each class must be a JSON object.")
        name = str(item.get("name", "")).strip()
        if not re.fullmatch(r"[A-Za-z_]\w*", name):
            raise ValueError(
                f"Invalid class name {name!r}; use one CamelCase word, e.g. MealPlan."
            )
        classes.append({
            "name": name,
            "attributes": as_str_list(item.get("attributes")),
            "methods": [normalize_method(m) for m in as_str_list(item.get("methods"))],
        })

    names = {c["name"] for c in classes}
    relationships = []
    raw_rels = data.get("relationships")
    for rel in raw_rels if isinstance(raw_rels, list) else []:
        if not isinstance(rel, dict):
            continue
        source, target = str(rel.get("from", "")), str(rel.get("to", ""))
        if source in names and target in names and source != target:
            relationships.append({
                "from": source,
                "to": target,
                "type": str(rel.get("type", "association")).lower(),
                "label": clean_label(rel.get("label", "")),
            })

    return {"classes": classes, "relationships": relationships}


def build_class_puml(model: dict) -> str:
    lines = ["@startuml"]
    for cls in model["classes"]:
        lines.append(f"class {cls['name']} {{")
        for attr in cls["attributes"]:
            lines.append(f"  +{attr}")
        for method in cls["methods"]:
            lines.append(f"  +{method}")
        lines.append("}")
    for rel in model["relationships"]:
        label = f" : {rel['label']}" if rel["label"] else ""
        if rel["type"] == "inheritance":
            lines.append(f"{rel['to']} <|-- {rel['from']}{label}")
        else:
            arrow = RELATION_ARROWS.get(rel["type"], "-->")
            lines.append(f"{rel['from']} {arrow} {rel['to']}{label}")
    lines.append("@enduml")
    return "\n".join(lines)


async def create_class_diagram(model_client, specs: list[dict]) -> dict:
    print("\n=== STAGE 3: CLASS DIAGRAM ===")

    # Condensed view of the specs keeps the prompt small for a 3B model.
    condensed = [
        {"id": s["id"], "name": s["name"], "main_flow": s["main_flow"]} for s in specs
    ]

    agent = make_agent(
        model_client,
        "ClassArchitectAgent",
        "You are an object-oriented software architect. Design a SIMPLE class "
        "model (3 to 8 classes) that supports every supplied use case. Reply "
        "with ONLY valid JSON and no commentary, shaped like: "
        '{"classes": [{"name": "MealPlan", "attributes": ["name: str"], '
        '"methods": ["add_restriction(text)"]}], '
        '"relationships": [{"from": "MealPlan", "to": "DietaryRestriction", '
        '"type": "composition", "label": "has"}]}. '
        "Class names must be single CamelCase words. Relationship type must be "
        "one of: association, composition, aggregation, dependency, inheritance. "
        "Do not include the user as a class.",
    )

    model = await ask_json(
        agent,
        "Design the class model for these use cases:\n"
        f"{json.dumps(condensed, indent=2)}",
        validate_class_model,
        "Class Architect Agent",
    )

    save_json_output("class_diagram.json", model)
    save_diagram_source("class_diagram.puml", build_class_puml(model))
    return model


# ---------------------------------------------------------------------
# STAGE 4 - SEQUENCE DIAGRAMS (one model call per use case)
# ---------------------------------------------------------------------

SEQ_LINE = re.compile(r"^(.+?)\s*(-->|->)\s*(.+?)\s*:\s*(.+)$")
MAX_SEQ_MESSAGES = 14


def parse_sequence_text(text: str, allowed: set[str]) -> list[dict]:
    """
    Parse plain-text sequence messages, one per line:
        Sender -> Receiver : label        (request)
        Receiver --> Sender : label       (return / reply)
    Lines that are not messages (fences, titles, chatter) are ignored.
    """
    messages: list[dict] = []
    for raw_line in text.splitlines():
        line = raw_line.strip().strip("`").strip()
        line = re.sub(r"^(?:[-*]|\d+[.)])\s*", "", line)  # bullets / numbering
        match = SEQ_LINE.match(line)
        if not match:
            continue
        sender, arrow, receiver, label = (g.strip() for g in match.groups())
        for participant in (sender, receiver):
            if participant not in allowed:
                raise ValueError(
                    f"Unknown participant {participant!r}. "
                    f"Use only these names exactly: {sorted(allowed)}."
                )
        messages.append({
            "from": sender,
            "to": receiver,
            "label": clean_label(label),
            "type": "return" if arrow == "-->" else "call",
        })

    if len(messages) < 2:
        raise ValueError(
            "Found fewer than 2 message lines. Write one message per line, "
            "like: User -> MenuController : selectCreateMealPlan()"
        )
    return messages[:MAX_SEQ_MESSAGES]


def build_sequence_puml(uc: dict, messages: list[dict], actor_names: set[str]) -> str:
    lines = ["@startuml", f"title {uc['id']} - {uc['name']}"]
    participants: list[str] = []
    for msg in messages:
        for name in (msg["from"], msg["to"]):
            if name not in participants:
                participants.append(name)
    for name in participants:
        kind = "actor" if name in actor_names else "participant"
        lines.append(f'{kind} "{name}" as {safe_id(name)}')
    for msg in messages:
        arrow = "-->" if msg["type"] == "return" else "->"
        lines.append(
            f"{safe_id(msg['from'])} {arrow} {safe_id(msg['to'])} : {msg['label']}"
        )
    lines.append("@enduml")
    return "\n".join(lines)


async def create_sequence_diagrams(
    model_client, use_cases: dict, specs: list[dict], class_model: dict
) -> list[dict]:
    print("\n=== STAGE 4: SEQUENCE DIAGRAMS ===")

    actor_names = set(use_cases["actors"])
    class_names = [c["name"] for c in class_model["classes"]]
    allowed = actor_names | set(class_names)
    class_summary = {c["name"]: c["methods"] for c in class_model["classes"]}
    spec_by_id = {s["id"]: s for s in specs}

    diagrams: list[dict] = []
    for uc in use_cases["use_cases"]:
        print(f"Sequence diagram for {uc['id']}: {uc['name']}")

        participant_list = ", ".join(sorted(allowed))
        agent = make_agent(
            model_client,
            "SequenceDesignerAgent",
            "You are a UML sequence-diagram designer. Write ONE sequence "
            "diagram as plain text, one message per line, in exactly this form:\n"
            "Sender -> Receiver : methodName()\n"
            "Use --> instead of -> for replies and returns, for example:\n"
            "MenuController --> User : show meal plan form\n"
            "Write 5 to 10 lines. Use ONLY these participant names, spelled "
            f"exactly: {participant_list}. Each request should call a method "
            "that exists on the receiving class. Output only the message "
            "lines: no JSON, no code fences, no explanations, no titles.",
        )

        messages = await ask_parsed(
            agent,
            f"Classes and their methods:\n{json.dumps(class_summary, indent=2)}\n\n"
            f"Use case: {uc['id']} - {uc['name']}\n"
            f"Main flow:\n{json.dumps(spec_by_id[uc['id']]['main_flow'], indent=2)}\n\n"
            "Now write the message lines.",
            lambda text: parse_sequence_text(text, allowed),
            f"Sequence {uc['id']}",
            retry_hint=(
                "Reply again with ONLY message lines like "
                "'Sender -> Receiver : label', one per line, nothing else."
            ),
            attempts=4,
        )

        save_diagram_source(
            f"seq_{uc['id']}.puml", build_sequence_puml(uc, messages, actor_names)
        )
        diagrams.append({
            "use_case_id": uc["id"],
            "title": uc["name"],
            "messages": messages,
        })

    save_json_output("sequence_diagrams.json", {"sequence_diagrams": diagrams})
    return diagrams


# ---------------------------------------------------------------------
# STAGE 5 - DESIGN REVIEW (Python checks + a short model summary)
# ---------------------------------------------------------------------

def run_design_checks(
    use_cases: dict, specs: list[dict], class_model: dict, diagrams: list[dict]
) -> list[str]:
    """Deterministic consistency checks across all design artifacts."""
    issues: list[str] = []
    uc_ids = {uc["id"] for uc in use_cases["use_cases"]}

    if not 4 <= len(uc_ids) <= 5:
        issues.append(f"Expected 4-5 use cases, found {len(uc_ids)}.")

    spec_ids = {s["id"] for s in specs}
    for missing in sorted(uc_ids - spec_ids):
        issues.append(f"{missing} has no specification.")

    seq_ids = {d["use_case_id"] for d in diagrams}
    for missing in sorted(uc_ids - seq_ids):
        issues.append(f"{missing} has no sequence diagram.")

    methods_by_class = {
        c["name"]: {m.split("(")[0].strip() for m in c["methods"]}
        for c in class_model["classes"]
    }
    for diagram in diagrams:
        for msg in diagram["messages"]:
            if msg["type"] != "call" or msg["to"] not in methods_by_class:
                continue
            method = msg["label"].split("(")[0].strip()
            if method not in methods_by_class[msg["to"]]:
                issues.append(
                    f"{diagram['use_case_id']}: '{msg['label']}' is not a method "
                    f"of {msg['to']} in the class diagram."
                )

    used = {
        name
        for d in diagrams
        for msg in d["messages"]
        for name in (msg["from"], msg["to"])
    }
    for cls in methods_by_class:
        if cls not in used:
            issues.append(f"Class {cls} never appears in any sequence diagram.")

    return issues


async def model_review_summary(
    model_client, use_cases: dict, class_model: dict, diagrams: list[dict], issues: list[str]
) -> str:
    """Optional short prose review from the model (off by default)."""
    agent = make_agent(
        model_client,
        "DesignReviewAgent",
        "You are an independent software design reviewer. In at most 6 "
        "sentences of plain prose, summarize the design's quality and "
        "explain any listed issues and how to fix them. Do not output JSON.",
    )
    result = await run_agent_task(
        agent,
        "Use cases: "
        f"{[uc['name'] for uc in use_cases['use_cases']]}\n"
        f"Classes: {[c['name'] for c in class_model['classes']]}\n"
        f"Sequence diagrams: {len(diagrams)}\n"
        f"Automated issues found: {json.dumps(issues)}",
    )
    return last_text(result)


async def review_design(
    model_client,
    use_cases: dict,
    specs: list[dict],
    class_model: dict,
    diagrams: list[dict],
) -> None:
    print("\n=== STAGE 5: DESIGN REVIEW / REFLECTION ===")

    issues = run_design_checks(use_cases, specs, class_model, diagrams)
    if issues:
        print("Automated consistency checks found these issues:")
        for issue in issues:
            print(f"  - {issue}")
    else:
        print("Automated consistency checks found no issues.")

    summary_text = ""
    if REVIEW_WITH_MODEL:
        try:
            summary_text = await model_review_summary(
                model_client, use_cases, class_model, diagrams, issues
            )
            print(f"\n[DesignReviewAgent]\n{summary_text}")
        except Exception as exc:  # the prose summary is optional
            print(f"Model review summary skipped: {exc}")
    else:
        print("(Model prose review skipped; set REVIEW_WITH_MODEL=1 to enable.)")

    save_json_output(
        "design_review.json",
        {"automated_issues": issues, "model_summary": summary_text},
    )


# ---------------------------------------------------------------------
# STAGE 6 - GENERATE APPLICATION AND TESTS
#
# A 3B model cannot write a whole app in one reply (it runs out of tokens
# or time and produces inconsistent code). So Python fixes the exact list of
# functions (the CONTRACT) and the model implements a few at a time. Python
# keeps only the requested functions, checks their signatures, and
# assembles app.py, so the pieces always fit together.
# ---------------------------------------------------------------------

APP_HEADER = '''"""Meal plan and grocery list command-line application (AI-generated)."""

import json
import os
from typing import List, Dict

MEAL_PLANS_FILE = "meal_plans.json"
GROCERY_LISTS_FILE = "grocery_lists.json"
'''

APP_FOOTER = '''

if __name__ == "__main__":
    main()
'''

# group, name, signature, description. Order here is the order in app.py.
APP_FUNCTIONS: list[dict[str, str]] = [
    # ---- storage + meal plan logic (no input/print) ----
    {"group": "meal_logic", "name": "load_json_list",
     "sig": "def load_json_list(path):",
     "doc": "Return the list stored in the JSON file at path. Return [] if the "
            "file does not exist or contains invalid JSON."},
    {"group": "meal_logic", "name": "save_json_list",
     "sig": "def save_json_list(path, items):",
     "doc": "Write the list items to the JSON file at path with indent=2."},
    {"group": "meal_logic", "name": "create_meal_plan",
     "sig": "def create_meal_plan(name, calories, protein, carbs, fiber, fat, restrictions=None):",
     "doc": "Return a dict with keys name, calories, protein, carbs, fiber, fat, "
            "restrictions. restrictions is a list of strings and defaults to an "
            "empty list. Does not save anything."},
    {"group": "meal_logic", "name": "save_meal_plan",
     "sig": "def save_meal_plan(plan, path=MEAL_PLANS_FILE):",
     "doc": "Append the plan dict to the list saved at path, using "
            "load_json_list and save_json_list."},
    {"group": "meal_logic", "name": "get_meal_plans",
     "sig": "def get_meal_plans(path=MEAL_PLANS_FILE):",
     "doc": "Return the list of saved meal plans using load_json_list."},
    {"group": "meal_logic", "name": "format_meal_plan",
     "sig": "def format_meal_plan(plan):",
     "doc": "Return a multi-line string describing a meal plan dict: name, daily "
            "calories, protein, carbs, fiber and fat in grams, and dietary "
            "restrictions (the word None when the list is empty)."},
    # ---- grocery list logic (no input/print) ----
    {"group": "grocery_logic", "name": "create_grocery_list",
     "sig": "def create_grocery_list(name):",
     "doc": "Return a dict {'name': name, 'items': []}."},
    {"group": "grocery_logic", "name": "add_grocery_item",
     "sig": "def add_grocery_item(grocery_list, item):",
     "doc": "Strip the item text. If it is empty return False. Otherwise append "
            "it to grocery_list['items'] and return True."},
    {"group": "grocery_logic", "name": "save_grocery_list",
     "sig": "def save_grocery_list(grocery_list, path=GROCERY_LISTS_FILE):",
     "doc": "Append the grocery list dict to the list saved at path, using "
            "load_json_list and save_json_list."},
    {"group": "grocery_logic", "name": "get_grocery_lists",
     "sig": "def get_grocery_lists(path=GROCERY_LISTS_FILE):",
     "doc": "Return the list of saved grocery lists using load_json_list."},
    {"group": "grocery_logic", "name": "format_grocery_list",
     "sig": "def format_grocery_list(grocery_list):",
     "doc": "Return a multi-line string with the list name and its numbered "
            "items, or '(no items)' when empty."},
    # ---- meal plan menus (interactive) ----
    {"group": "meal_ui", "name": "prompt_number",
     "sig": "def prompt_number(prompt):",
     "doc": "Repeatedly call input(prompt) until the user types a non-negative "
            "whole number, then return it as an int."},
    {"group": "meal_ui", "name": "create_meal_plan_menu",
     "sig": "def create_meal_plan_menu():",
     "doc": "Interactive. Ask for the plan name, then daily calories, protein "
            "(g), carbs (g), fiber (g) and fat (g) using prompt_number. Ask for "
            "optional dietary restrictions as comma-separated text (blank means "
            "none). Build the plan with create_meal_plan, save it with "
            "save_meal_plan and print a confirmation. Then show a small menu "
            "(1. Create another meal plan, 2. Return to main menu) and loop "
            "until the user chooses 2."},
    {"group": "meal_ui", "name": "view_meal_plans_menu",
     "sig": "def view_meal_plans_menu():",
     "doc": "Interactive. Print every saved meal plan using get_meal_plans and "
            "format_meal_plan (print 'No saved meal plans.' if there are none). "
            "Then wait for the user to press Enter to return to the main menu."},
    # ---- grocery menus (interactive) ----
    {"group": "grocery_ui", "name": "create_grocery_list_menu",
     "sig": "def create_grocery_list_menu():",
     "doc": "Interactive. Ask for a list name, build it with create_grocery_list, "
            "then repeatedly ask for an item (tell the user to type 'done' when "
            "finished) and add each with add_grocery_item until the user types "
            "done. Save with save_grocery_list, print a confirmation, and "
            "return to the main menu."},
    {"group": "grocery_ui", "name": "view_grocery_lists_menu",
     "sig": "def view_grocery_lists_menu():",
     "doc": "Interactive. Print every saved grocery list using get_grocery_lists "
            "and format_grocery_list (print 'No saved grocery lists.' if none). "
            "Then wait for the user to press Enter to return to the main menu."},
    # ---- main menu ----
    {"group": "main_ui", "name": "main",
     "sig": "def main():",
     "doc": "Loop showing the main menu: 1. Create a meal plan, 2. View saved "
            "meal plans, 3. Create a grocery list, 4. View saved grocery lists, "
            "5. Quit. Call create_meal_plan_menu, view_meal_plans_menu, "
            "create_grocery_list_menu or view_grocery_lists_menu for options "
            "1-4. Print a goodbye message and return on 5. Print an error for "
            "anything else."},
]

LOGIC_GROUPS = {"meal_logic", "grocery_logic"}
APP_NAMES = {f["name"] for f in APP_FUNCTIONS}
APP_CONSTANTS = {"MEAL_PLANS_FILE", "GROCERY_LISTS_FILE"}


def contract_text() -> str:
    return "\n\n".join(f"{f['sig']}\n    # {f['doc']}" for f in APP_FUNCTIONS)


def parse_functions(text: str, wanted: list[str], logic_only: bool) -> str:
    """
    Take a model reply, keep ONLY the wanted function definitions, verify each
    signature matches the contract, and return their source code.
    """
    code = extract_code(text)
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise ValueError(f"The code has a syntax error: {exc.msg} (line {exc.lineno}).") from None

    found = {
        node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    missing = [name for name in wanted if name not in found]
    if missing:
        raise ValueError(
            f"Missing function(s): {missing}. Define exactly these functions: {wanted}."
        )

    by_name = {f["name"]: f for f in APP_FUNCTIONS}
    pieces = []
    for name in wanted:
        node = found[name]
        expected = ast.parse(by_name[name]["sig"] + " pass").body[0]
        if [a.arg for a in node.args.args] != [a.arg for a in expected.args.args]:
            raise ValueError(
                f"Wrong parameters for {name}. Use exactly: {by_name[name]['sig']}"
            )
        if logic_only:
            for call in ast.walk(node):
                if (
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Name)
                    and call.func.id in {"input", "print"}
                ):
                    raise ValueError(
                        f"{name} must not call {call.func.id}(); it must only "
                        "take arguments and return values."
                    )
        pieces.append(ast.get_source_segment(code, node))
    return "\n\n\n".join(pieces)


def validate_test_code(code: str) -> None:
    """Check the generated tests only use things that exist in the contract."""
    tree = ast.parse(code)
    if "unittest" not in code:
        raise ValueError("test_scenarios.py must use unittest.")

    used: set[str] = set()
    imports_app = False
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "app":
            imports_app = True
            used.update(alias.name for alias in node.names if alias.name != "*")
        elif isinstance(node, ast.Import) and any(a.name == "app" for a in node.names):
            imports_app = True
        elif (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "app"
        ):
            used.add(node.attr)

    if not imports_app:
        raise ValueError("test_scenarios.py must import the app module.")

    unknown = sorted(used - APP_NAMES - APP_CONSTANTS)
    if unknown:
        raise ValueError(
            f"The tests use names that do not exist in app.py: {unknown}. "
            f"Only these exist: {sorted(APP_NAMES)}."
        )

    called_ui = sorted(
        used & {f["name"] for f in APP_FUNCTIONS if f["group"].endswith("_ui")}
    )
    if called_ui:
        raise ValueError(
            f"Do not test interactive functions {called_ui}; test only the "
            "logic functions."
        )


async def generate_application(
    model_client, specs: list[dict], class_model: dict
) -> None:
    print("\n=== STAGE 6: CODE GENERATION ===")

    context = (
        "Design context (for naming ideas only): use cases = "
        f"{[s['name'] for s in specs]}; classes = "
        f"{[c['name'] for c in class_model['classes']]}."
    )

    # Group the contract while keeping its order.
    groups: dict[str, list[str]] = {}
    for func in APP_FUNCTIONS:
        groups.setdefault(func["group"], []).append(func["name"])

    implemented: dict[str, str] = {}
    for group, names in groups.items():
        print(f"Implementing {group}: {', '.join(names)}")
        logic_only = group in LOGIC_GROUPS

        agent = make_agent(
            model_client,
    "PythonCoderAgent",
    "You are a senior Python developer. Implement only the requested "
    "functions using the provided contract. Return one fenced Python "
    "code block with the exact function signatures.\n"
    "Follow these requirements:\n"
    "1. Save JSON data as a list of dictionaries, not a dictionary.\n"
    "2. load_json_list must return a list or an empty list.\n"
    "3. Always call save_meal_plan after creating a meal plan.\n"
    "4. Display calories in kcal and nutrients in grams.\n"
    "5. Convert dietary restrictions into a list of strings.\n"
    "6. Use existing grocery functions to create and save lists.\n"
    "7. Format grocery items using enumerate, without extra helpers.\n"
    "8. Preserve previously saved records.\n"
    "9. Handle invalid and empty user input.\n"
    "10. Avoid recursive menu calls.\n"
    "Create the grocery_list dictionary once before the input loop. "
    "Add every item to that same dictionary and call save_grocery_list(grocery_list) after the loop. "
    "Use create_meal_plan() to construct the meal plan. "
    "Always call save_meal_plan(plan) before printing a success message. "
    "Allow blank dietary restrictions and convert them to an empty list. "
    "Create the grocery_list dictionary once before the input loop. "
    "Add every item to that same dictionary. "
    "Call save_grocery_list(grocery_list) after the loop. "
    "Do not add edit or delete functionality. "
    "Do not call undefined helper functions. "
    + (
        "Do not use input() or print() in logic functions."
        if logic_only
        else
        "Use input() and print() for user interaction. "
        "Call existing contract functions using their exact names."
    ),
        )

        source = await ask_parsed(
            agent,
            f"{APP_SUMMARY}\n\n{context}\n\n"
            f"CONTRACT (all functions in app.py):\n{contract_text()}\n\n"
            f"Implement ONLY these functions now: {', '.join(names)}",
            lambda text, n=names, lo=logic_only: parse_functions(text, n, lo),
            f"Coder {group}",
            retry_hint=(
                "Reply again with ONE fenced python code block containing only "
                "the requested functions."
            ),
        )
        implemented[group] = source

    app_code = APP_HEADER + "\n\n" + "\n\n\n".join(implemented.values()) + APP_FOOTER
    ast.parse(app_code)  # final safety check on the assembled file
    write_generated_file("app.py", app_code)

    # ---- test_scenarios.py ----
    tester = make_agent(
        model_client,
        "PythonTesterAgent",
        "You are a Python test engineer. Write ONE complete test file and "
        "reply with exactly one fenced ```python code block containing the "
        "whole file and nothing else. Rules: use only unittest and the "
        "standard library; add the file's own directory to sys.path "
        "(os.path.dirname(os.path.abspath(__file__))) BEFORE 'import app'; "
        "test ONLY the logic functions (never the menu functions, which call "
        "input()); use ONLY function names that appear in the contract; "
        "always pass an explicit path inside a tempfile.TemporaryDirectory() "
        "to functions that save or load, so no real data files are touched; "
        "use assertions; finish with if __name__ == '__main__': unittest.main().",
    )

    test_code = await ask_code(
        tester,
        "Write test_scenarios.py for app.py. Logic functions available to "
        "test (the menu functions must NOT be tested):\n\n"
        + "\n\n".join(
            f"{f['sig']}\n    # {f['doc']}"
            for f in APP_FUNCTIONS
            if f["group"] in LOGIC_GROUPS
        ),
        validate_test_code,
        "Python Tester (test_scenarios.py)",
    )
    write_generated_file("test_scenarios.py", test_code)


# ---------------------------------------------------------------------
# RUN GENERATED TESTS
# ---------------------------------------------------------------------

def run_generated_tests() -> None:
    print("\n=== RUNNING GENERATED TESTS ===")
    test_file = GENERATED_APP_DIR / "test_scenarios.py"

    if not test_file.exists():
        print("Tests were not generated; skipping test execution.")
        return

    print(
        "Note: this runs AI-generated Python code locally. "
        "Review the generated files before running them."
    )

    try:
        result = subprocess.run(
            [sys.executable, test_file.name],
            cwd=GENERATED_APP_DIR,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        print(result.stdout)
        if result.stderr:
            print(result.stderr)
        if result.returncode == 0:
            print("SUCCESS: generated tests passed.")
        else:
            print(f"WARNING: generated tests exited with code {result.returncode}.")
    except subprocess.TimeoutExpired:
        print("WARNING: generated tests exceeded the 120-second timeout.")


# ---------------------------------------------------------------------
# MAIN PROGRAM
# ---------------------------------------------------------------------

async def main() -> None:
    model_client = build_model_client()

    try:
        print("Starting the AutoGen 0.7.5 Software Engineering project.")
        print(f"Model: {os.getenv('OLLAMA_MODEL', 'llama3.2:3b')}")
        print(f"Ollama host: {os.getenv('OLLAMA_HOST', 'http://localhost:11434')}")
        print(f"Resume mode: {'on (set FRESH=1 to redo everything)' if RESUME else 'off'}")

        def done(*names: str) -> bool:
            """True when resuming and every named output file already exists."""
            return RESUME and all((OUTPUTS_DIR / n).exists() for n in names)

        if done("use_cases.json"):
            print("\n[resume] Stage 1 already done; loading use_cases.json")
            use_cases = read_json_output("use_cases.json")
        else:
            use_cases = await create_use_cases(model_client)

        if done("use_case_specs.json"):
            print("[resume] Stage 2 already done; loading use_case_specs.json")
            specs = read_json_output("use_case_specs.json")["use_case_specs"]
        else:
            specs = await create_use_case_specs(model_client, use_cases)

        if done("class_diagram.json"):
            print("[resume] Stage 3 already done; loading class_diagram.json")
            class_model = read_json_output("class_diagram.json")
        else:
            class_model = await create_class_diagram(model_client, specs)

        if done("sequence_diagrams.json"):
            print("[resume] Stage 4 already done; loading sequence_diagrams.json")
            diagrams = read_json_output("sequence_diagrams.json")["sequence_diagrams"]
        else:
            diagrams = await create_sequence_diagrams(
                model_client, use_cases, specs, class_model
            )

        await review_design(model_client, use_cases, specs, class_model, diagrams)

        if RESUME and (GENERATED_APP_DIR / "app.py").exists() and (
            GENERATED_APP_DIR / "test_scenarios.py"
        ).exists():
            print("\n[resume] Stage 6 already done; using existing generated files")
        else:
            await generate_application(model_client, specs, class_model)

        run_generated_tests()

        print("\nPipeline finished.")
        print(f"Design files: {OUTPUTS_DIR.resolve()}")
        print(f"Generated app: {GENERATED_APP_DIR.resolve()}")
        print("\nTo run the generated application:")
        print(f'  cd "{GENERATED_APP_DIR}"')
        print("  python app.py")

    finally:
        await model_client.close()


if __name__ == "__main__":
    asyncio.run(main())
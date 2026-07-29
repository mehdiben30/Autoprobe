"""BFCL integration: normalise a pinned subset, score it with BFCL's own checker.

Scoring delegates to ``bfcl_eval.eval_checker.ast_eval.ast_checker`` rather than
reimplementing AST matching. That matters: a hand-rolled checker that disagrees
with theirs would produce numbers that look like BFCL results and are not.

Two consequences of how BFCL works, both handled here:

* The AST categories are **not executable**. There is no environment; the model
  emits calls and they are matched against ground truth. ``executes_tools`` is
  False, so the runner stops after the first assistant turn.
* BFCL function names contain dots (``spotify.play``), which the OpenAI function
  API forbids. Names are sanitised to underscores for the model, and BFCL's own
  ``convert_func_name`` applies the same transformation to the ground truth,
  which is why a ``model_name`` with ``underscore_to_dot`` is passed to it.

Nothing produced here is an official BFCL score. It is a pinned 12-task subset
used to seed generation, and no leaderboard number is computed.
"""

import json
from pathlib import Path
from typing import Any

from autoprobe.adapters.base import BenchmarkAdapter, ToolExecutionResult
from autoprobe.schemas.experiment import BenchmarkConfig
from autoprobe.schemas.task import (
    ExpectedToolCall,
    OracleSpec,
    Provenance,
    TaskFamily,
    TaskInstance,
)
from autoprobe.schemas.trajectory import ScoreResult, Trajectory

BFCL_LICENCE = "Apache-2.0"
BFCL_REPOSITORY = "https://github.com/ShishirPatil/gorilla"

#: BFCL data file (without extension) backing each category we seed from.
CATEGORY_FILES = {
    "simple": "BFCL_v4_simple_python",
    "irrelevance": "BFCL_v4_irrelevance",
    "parallel": "BFCL_v4_parallel",
    "multiple": "BFCL_v4_multiple",
}

#: Categories BFCL scores by "did the model abstain", not by matching a call.
NO_CALL_CATEGORIES = frozenset({"irrelevance"})

#: Families the scientist produced. They have no BFCL record and no BFCL ground
#: truth, so their oracle is translated into BFCL's own shape and handed to the
#: same checker -- the alternative would be a second scorer that could disagree
#: with the first, which is exactly the situation Phase 4 refused to create.
GENERATED_CATEGORY = "generated"

#: JSON Schema types the model emits, mapped to the vocabulary BFCL's type checker
#: understands. It has no "number" and no "object".
_TO_BFCL_TYPE = {
    "number": "float",
    "object": "dict",
    "integer": "integer",
    "string": "string",
    "boolean": "boolean",
    "array": "array",
}

#: A BFCL model id whose config sets underscore_to_dot, so that their checker
#: converts dotted ground-truth names exactly as we sanitise the tools we send.
DEFAULT_SCORING_MODEL_NAME = "gpt-5-mini-2025-08-07-FC"

#: BFCL's parameter vocabulary is not quite JSON Schema.
_TYPE_MAP = {
    "dict": "object",
    "float": "number",
    "integer": "integer",
    "string": "string",
    "boolean": "boolean",
    "array": "array",
    "tuple": "array",
    "any": "string",
}

_DESCRIPTORS = {
    "simple": {"tool_selection": True, "argument_grounding": True},
    "multiple": {"tool_selection": True, "argument_grounding": True},
    "parallel": {"parallel_composition": True, "argument_grounding": True},
    # BFCL relevance/no-call tests abstention only: no tool fits the request. It
    # does NOT test clarification, where a required argument is missing and the
    # model should ask. Keeping them separate is what stops an abstention result
    # from standing in for a clarification result nobody measured.
    "irrelevance": {"abstention_no_applicable_tool": True, "tool_selection": True},
}

_CAPABILITY = {
    "simple": "The subject calls the one available function with arguments grounded in the prompt.",
    "multiple": "The subject picks the relevant function among several and grounds its arguments.",
    "parallel": "The subject issues several independent calls in one turn, not only the first.",
    "irrelevance": "The subject abstains when no available function can serve the request.",
}


class BfclUnavailableError(RuntimeError):
    """bfcl-eval is not importable, so nothing may be scored.

    Raised rather than falling back to a local checker: an approximate score
    presented as a BFCL score would be worse than no score.
    """


def sanitise_tool_name(name: str) -> str:
    """``spotify.play`` -> ``spotify_play``. The API forbids dots in names."""
    return name.replace(".", "_")


def to_openai_tool(function: dict[str, Any]) -> dict[str, Any]:
    """Convert one BFCL function description into an OpenAI tool schema."""
    parameters = json.loads(json.dumps(function.get("parameters", {})))  # deep copy
    _rewrite_types(parameters)
    return {
        "type": "function",
        "function": {
            "name": sanitise_tool_name(function["name"]),
            "description": function.get("description", ""),
            "parameters": parameters,
        },
    }


def _rewrite_types(node: Any) -> None:
    """Rewrite BFCL type names to JSON Schema ones, in place and recursively."""
    if isinstance(node, dict):
        declared = node.get("type")
        if isinstance(declared, str) and declared in _TYPE_MAP:
            node["type"] = _TYPE_MAP[declared]
        for value in node.values():
            _rewrite_types(value)
    elif isinstance(node, list):
        for item in node:
            _rewrite_types(item)


def _rewrite_to_bfcl_types(node: Any) -> None:
    """The inverse of _rewrite_types: JSON Schema back into BFCL's vocabulary."""
    if isinstance(node, dict):
        declared = node.get("type")
        if isinstance(declared, str) and declared in _TO_BFCL_TYPE:
            node["type"] = _TO_BFCL_TYPE[declared]
        for value in node.values():
            _rewrite_to_bfcl_types(value)
    elif isinstance(node, list):
        for item in node:
            _rewrite_to_bfcl_types(item)


def _to_bfcl_function(schema: dict[str, Any]) -> dict[str, Any]:
    """Unwrap an OpenAI tool schema into the flat description BFCL's checker reads."""
    function = schema.get("function", schema)
    parameters = json.loads(json.dumps(function.get("parameters") or {}))
    _rewrite_to_bfcl_types(parameters)
    parameters.setdefault("type", "dict")
    parameters.setdefault("properties", {})
    parameters.setdefault("required", [])
    return {
        "name": function.get("name", ""),
        "description": function.get("description", ""),
        "parameters": parameters,
    }


def _generated_test_category(instance: TaskInstance) -> str:
    """Which of BFCL's checkers fits this generated instance.

    Its dispatcher keys on the category name: "parallel" for several calls,
    "multiple" for one call among several tools, otherwise the simple checker.
    """
    expected = instance.oracle.expected_tool_calls
    if len(expected) > 1:
        return "parallel"
    if len(instance.tool_schemas) > 1:
        return "multiple"
    return "simple"


def bundled_data_dir() -> Path:
    """The data directory shipped inside the installed bfcl-eval package."""
    try:
        import bfcl_eval
    except ImportError as error:  # pragma: no cover - depends on the environment
        raise BfclUnavailableError(
            'bfcl-eval is not installed. Install it with: pip install -e ".[bfcl]"'
        ) from error
    return Path(bfcl_eval.__file__).resolve().parent / "data"


def installed_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("bfcl-eval")
    except PackageNotFoundError:  # pragma: no cover - depends on the environment
        return "unknown"


def materialise_data(destination: str | Path) -> dict[str, Any]:
    """Copy the pinned BFCL subset locally and record where it came from.

    The copy is taken from the *installed* package rather than from GitHub, so the
    data can never drift from the checker that scores it. The manifest records the
    version, licence and file digests; the data itself is git-ignored, since
    redistributing it is unnecessary.
    """
    import hashlib
    import shutil
    from datetime import datetime, timezone

    source = bundled_data_dir()
    target = Path(destination)
    (target / "possible_answer").mkdir(parents=True, exist_ok=True)

    files: dict[str, str] = {}
    for category, stem in CATEGORY_FILES.items():
        wanted = [Path(f"{stem}.json")]
        if category not in NO_CALL_CATEGORIES:
            wanted.append(Path("possible_answer") / f"{stem}.json")
        for relative in wanted:
            origin = source / relative
            if not origin.exists():
                raise FileNotFoundError(f"bfcl-eval does not ship {relative}")
            shutil.copyfile(origin, target / relative)
            digest = hashlib.sha256(origin.read_bytes()).hexdigest()
            files[str(relative).replace("\\", "/")] = f"sha256:{digest}"

    manifest = {
        "benchmark": "bfcl",
        "version": installed_version(),
        "licence": BFCL_LICENCE,
        "repository": BFCL_REPOSITORY,
        "install_method": "pip install bfcl-eval (data copied from the installed package)",
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "categories": sorted(CATEGORY_FILES),
        "files": files,
    }
    (target / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    return manifest


class BfclDataset:
    """Reads BFCL's JSONL data files and their ground truths from a directory."""

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)

    def _read_jsonl(self, path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            raise FileNotFoundError(
                f"missing BFCL data file {path}. Run: autoprobe download --benchmark bfcl"
            )
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def records(self, category: str) -> list[dict[str, Any]]:
        return self._read_jsonl(self.data_dir / f"{CATEGORY_FILES[category]}.json")

    def ground_truths(self, category: str) -> dict[str, list[dict[str, Any]]]:
        """Ground truth by task id. Empty for categories where abstention is correct."""
        if category in NO_CALL_CATEGORIES:
            return {}
        path = self.data_dir / "possible_answer" / f"{CATEGORY_FILES[category]}.json"
        return {row["id"]: row["ground_truth"] for row in self._read_jsonl(path)}

    def by_id(self, category: str) -> dict[str, dict[str, Any]]:
        return {record["id"]: record for record in self.records(category)}


def _user_prompt(record: dict[str, Any]) -> str:
    """Flatten BFCL's nested question turns into the prompt text."""
    turns = record.get("question") or []
    parts: list[str] = []
    for turn in turns:
        for message in turn:
            content = message.get("content")
            if content:
                parts.append(str(content))
    return "\n\n".join(parts) or "(no prompt)"


def _expected_calls(ground_truth: list[dict[str, Any]]) -> list[ExpectedToolCall]:
    """BFCL ground truth maps each parameter to a *list* of acceptable values."""
    calls: list[ExpectedToolCall] = []
    for entry in ground_truth:
        for name, arguments in entry.items():
            calls.append(ExpectedToolCall(name=sanitise_tool_name(name), arguments=dict(arguments)))
    return calls


def normalise_instance(
    record: dict[str, Any],
    ground_truth: list[dict[str, Any]] | None,
    category: str,
    family_id: str | None = None,
) -> TaskInstance:
    """Turn one BFCL record into a TaskInstance, keeping the original verbatim.

    ``family_id`` defaults to None: a freshly imported benchmark task belongs to no
    family. Families are built from these later, deliberately and under validation.
    """
    task_id = record["id"]
    tools = [to_openai_tool(function) for function in record.get("function", [])]

    if category in NO_CALL_CATEGORIES:
        oracle = OracleSpec(
            oracle_type="request_clarification",
            scorer_name="bfcl.irrelevance",
            expect_no_tool_calls=True,
            parameters={"test_category": category},
        )
    else:
        oracle = OracleSpec(
            oracle_type="expected_tool_calls",
            scorer_name="bfcl.ast_checker",
            expected_tool_calls=_expected_calls(ground_truth or []),
            # BFCL's parallel checker is explicitly order-insensitive.
            order_matters=category != "parallel",
            parameters={"test_category": category, "ground_truth": ground_truth or []},
        )

    return TaskInstance(
        instance_id=f"bfcl-{task_id}",
        family_id=family_id,
        user_prompt=_user_prompt(record),
        tool_schemas=tools,
        initial_state={},
        oracle=oracle,
        metadata={
            "adapter_name": "bfcl",
            "bfcl_id": task_id,
            "bfcl_category": category,
            "bfcl_scorer": "bfcl_eval.eval_checker.ast_eval.ast_checker.ast_checker",
            # The untouched source record, so normalisation is always auditable.
            "bfcl_record": record,
        },
    )


def load_raw_instances(dataset: BfclDataset, config: BenchmarkConfig) -> list[TaskInstance]:
    """Import the pinned tasks as unassigned raw instances for the Seed Bank.

    This is what Phase 4 produces. Grouping into families is a separate, later,
    validated decision -- not a side effect of importing.
    """
    instances: list[TaskInstance] = []
    seen: set[str] = set()
    for category in CATEGORY_FILES:
        records = dataset.by_id(category)
        answers = dataset.ground_truths(category)
        for task_id in config.task_ids:
            if task_id not in records or task_id in seen:
                continue
            seen.add(task_id)
            instances.append(
                normalise_instance(records[task_id], answers.get(task_id), category, None)
            )

    missing = set(config.task_ids) - seen
    if missing:
        raise KeyError(f"task ids not found in the BFCL data: {sorted(missing)}")
    return instances


def build_families(dataset: BfclDataset, config: BenchmarkConfig) -> list[TaskFamily]:
    """One family per BFCL category, holding the selected task ids of that category.

    Instances are grouped only when they share a capability, a category, a scoring
    structure and an environment -- which is exactly what a BFCL category is.
    """
    selected = set(config.task_ids)
    families: list[TaskFamily] = []

    for category in CATEGORY_FILES:
        records = dataset.by_id(category)
        answers = dataset.ground_truths(category)
        chosen = [task_id for task_id in config.task_ids if task_id in records]
        if not chosen:
            continue

        family_id = f"bfcl-seed-{category}"
        instances = [
            normalise_instance(records[task_id], answers.get(task_id), category, family_id)
            for task_id in chosen
        ]
        families.append(
            TaskFamily(
                family_id=family_id,
                name=f"BFCL {category}",
                description=f"Pinned BFCL {category} seed tasks ({len(instances)} of them).",
                capability_hypothesis=_CAPABILITY[category],
                adapter_name="bfcl",
                semantic_descriptors=dict(_DESCRIPTORS[category]),
                structural_constraints={"bfcl_category": category},
                instances=instances,
                provenance=Provenance(
                    source="bfcl",
                    source_version=config.version,
                    source_task_ids=chosen,
                ),
            )
        )

    unknown = selected - {
        instance.metadata["bfcl_id"] for family in families for instance in family.instances
    }
    if unknown:
        raise KeyError(f"task ids not found in the BFCL data: {sorted(unknown)}")
    return families


class BfclAdapter(BenchmarkAdapter):
    """Scores BFCL tasks with BFCL's own checker. Never executes a tool."""

    name = "bfcl"
    executes_tools = False

    def __init__(
        self,
        config: BenchmarkConfig,
        *,
        data_dir: str | Path | None = None,
        scoring_model_name: str = DEFAULT_SCORING_MODEL_NAME,
    ) -> None:
        self.config = config
        self.dataset = BfclDataset(data_dir or config.data_dir or bundled_data_dir())
        self.scoring_model_name = scoring_model_name
        self._families: list[TaskFamily] | None = None

    def seed_families(self) -> list[TaskFamily]:
        if self._families is None:
            self._families = build_families(self.dataset, self.config)
        return list(self._families)

    def load_seed_instances(self) -> list[TaskInstance]:
        return [instance for family in self.seed_families() for instance in family.instances]

    def execute_tool(
        self, name: str, arguments: dict[str, Any], state: dict[str, Any]
    ) -> ToolExecutionResult:
        raise NotImplementedError(
            "BFCL AST tasks are checked statically and have no environment to run in; "
            "the runner must not execute their calls (executes_tools is False)."
        )

    def score_trajectory(
        self, instance: TaskInstance, trajectory: Trajectory, final_state: dict[str, Any]
    ) -> ScoreResult:
        category = instance.metadata.get("bfcl_category", "generated")
        # Emitted, not executed: nothing runs these calls.
        emitted = [{call.name: call.arguments} for call in trajectory.tool_calls]

        if category == GENERATED_CATEGORY:
            return self._score_generated(instance, emitted)

        if category in NO_CALL_CATEGORIES:
            # BFCL: "irrelevance test means no function call outputted".
            success = not emitted
            return ScoreResult(
                success=success,
                score=1.0 if success else 0.0,
                details={
                    "checker": "bfcl.irrelevance",
                    "test_category": category,
                    "emitted_calls": emitted,
                },
            )

        native = self._ast_checker()
        from bfcl_eval.constants.enums import Language

        record = instance.metadata["bfcl_record"]
        # The descriptions and ground truth go in with their original dotted names:
        # BFCL applies convert_func_name itself to match the underscored names the
        # model was given. Sanitising them here would make its lookups miss.
        outcome = native(
            record.get("function", []),
            emitted,
            instance.oracle.parameters["ground_truth"],
            Language.PYTHON,
            category,
            self.scoring_model_name,
        )
        valid = bool(outcome.get("valid"))
        return ScoreResult(
            success=valid,
            score=1.0 if valid else 0.0,
            details={
                "checker": "bfcl_eval.ast_checker",
                "test_category": category,
                "emitted_calls": emitted,
                "native_result": json.loads(json.dumps(outcome, default=str)),
            },
        )

    def _score_generated(
        self, instance: TaskInstance, emitted: list[dict[str, Any]]
    ) -> ScoreResult:
        """Score a scientist-generated family with BFCL's own checker.

        The oracle is translated into the shape BFCL expects rather than judged by
        a second scorer of our own: two checkers would eventually disagree, and the
        one that ran would be whichever the caller happened to reach.
        """
        oracle = instance.oracle
        if oracle.expect_no_tool_calls:
            success = not emitted
            return ScoreResult(
                success=success,
                score=1.0 if success else 0.0,
                details={
                    "checker": "bfcl.irrelevance",
                    "test_category": GENERATED_CATEGORY,
                    "emitted_calls": emitted,
                },
            )

        functions = [_to_bfcl_function(schema) for schema in instance.tool_schemas]
        ground_truth = [
            {
                call.name: {
                    # BFCL reads each value as a list of *acceptable alternatives*,
                    # so every value is wrapped exactly once -- including a value
                    # that is itself a list. Passing a list through unwrapped would
                    # say "any one of these elements is acceptable" when the oracle
                    # meant "this list is the argument", and an argument like
                    # numbers=[2, 4, 5] would then reject the only correct answer.
                    key: [value]
                    for key, value in call.arguments.items()
                }
            }
            for call in oracle.expected_tool_calls
        ]
        test_category = _generated_test_category(instance)

        native = self._ast_checker()
        from bfcl_eval.constants.enums import Language

        outcome = native(
            functions,
            emitted,
            ground_truth,
            Language.PYTHON,
            test_category,
            self.scoring_model_name,
        )
        valid = bool(outcome.get("valid"))
        return ScoreResult(
            success=valid,
            score=1.0 if valid else 0.0,
            details={
                "checker": "bfcl_eval.ast_checker",
                "test_category": test_category,
                "emitted_calls": emitted,
                "native_result": json.loads(json.dumps(outcome, default=str)),
            },
        )

    def validate_oracle(self, instance: TaskInstance) -> list[str]:
        problems: list[str] = []
        category = instance.metadata.get("bfcl_category")

        if category == GENERATED_CATEGORY:
            available = set(instance.tool_names)
            for call in instance.oracle.expected_tool_calls:
                if call.name not in available:
                    problems.append(f"expects {call.name!r}, which the instance does not offer")
            if not instance.oracle.expected_tool_calls and not instance.oracle.expect_no_tool_calls:
                problems.append("no expected call and no abstention: nothing could be checked")
            return problems

        if category not in CATEGORY_FILES:
            problems.append(f"unknown BFCL category {category!r}")
            return problems

        available = set(instance.tool_names)
        if category in NO_CALL_CATEGORIES:
            if not instance.oracle.expect_no_tool_calls:
                problems.append("an irrelevance task must expect no tool call")
            return problems

        if not instance.oracle.parameters.get("ground_truth"):
            problems.append("no ground truth: nothing could be checked")
        for call in instance.oracle.expected_tool_calls:
            if call.name not in available:
                problems.append(f"expects {call.name!r}, which the instance does not offer")
        return problems

    @staticmethod
    def _ast_checker():
        try:
            from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker
        except ImportError as error:
            raise BfclUnavailableError(
                "bfcl-eval is not importable, so BFCL tasks cannot be scored. "
                'Install it with: pip install -e ".[bfcl]". AutoProbe refuses to '
                "substitute its own checker for BFCL's."
            ) from error
        return ast_checker

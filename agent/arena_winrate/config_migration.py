"""Migrate saved arena selectors and approved defaults during local installation."""

from __future__ import annotations

import json
import argparse
from uuid import uuid4
from typing import Any
from pathlib import Path
from dataclasses import field, dataclass
from collections.abc import Mapping, MutableMapping, MutableSequence

PERIOD_OPTION_NAME = "竞技场期数"
STRATEGY_OPTION = "竞技场选敌策略"
WIN_RATE_INPUTS = "竞技场胜率参数"
EXPECTED_PT_INPUTS = "竞技场期望模拟参数"
PERIOD_CONFIG_NODE = "ChallengeSeasonConfig"
LEGACY_SEASON_FIELDS = ("arena_win_rate_season", "arena_own_score_season")
TIMEOUT_OPTIONS = {
    "arena_win_rate_timeout_seconds": WIN_RATE_INPUTS,
    "arena_own_score_timeout_seconds": "arena_recalculate_own_score_parameters",
}


class ArenaPeriodMigrationError(RuntimeError):
    """Raised when an instance cannot be migrated without guessing."""


def _period_case_selection(case: Mapping[str, Any]) -> object:
    pipeline_override = case.get("pipeline_override")
    if not isinstance(pipeline_override, Mapping):
        raise ArenaPeriodMigrationError("fixed arena period case has no pipeline override")

    selections: list[object] = []
    for node_name, parameter_name in (
        (PERIOD_CONFIG_NODE, "attach"),
        ("ChallengeChoose", "custom_action_param"),
    ):
        node = pipeline_override.get(node_name)
        parameters = node.get(parameter_name) if isinstance(node, Mapping) else None
        if isinstance(parameters, Mapping) and "season" in parameters:
            selections.append(parameters["season"])
    if not selections:
        raise ArenaPeriodMigrationError("fixed arena period case has no season value")
    if any(selection != selections[0] for selection in selections[1:]):
        raise ArenaPeriodMigrationError("fixed arena period case has conflicting season values")
    return selections[0]


@dataclass(frozen=True)
class ArenaPeriodSelectionCatalog:
    index_by_value: Mapping[str | int, int]
    value_by_index: tuple[str | int, ...]
    default_index: int
    timeout_defaults: Mapping[str, str] = field(default_factory=dict)
    strategy_names: tuple[str, ...] = ()
    nested_pt_fields: tuple[str, ...] = ()

    @classmethod
    def from_interface(cls, value: Mapping[str, Any]) -> "ArenaPeriodSelectionCatalog":
        options = value.get("option")
        if not isinstance(options, Mapping):
            raise ArenaPeriodMigrationError("interface option catalog is missing")
        period = options.get(PERIOD_OPTION_NAME)
        if not isinstance(period, Mapping) or period.get("type") != "select":
            raise ArenaPeriodMigrationError("fixed arena period selector is missing")
        cases = period.get("cases")
        default_case = period.get("default_case")
        if not isinstance(cases, list) or not cases or not isinstance(default_case, str):
            raise ArenaPeriodMigrationError("fixed arena period selector is invalid")

        index_by_value: dict[str | int, int] = {}
        default_index: int | None = None
        for index, case in enumerate(cases):
            if not isinstance(case, Mapping):
                raise ArenaPeriodMigrationError("fixed arena period case is invalid")
            if case.get("name") == default_case:
                default_index = index
            selection = _period_case_selection(case)
            if (
                selection != "latest"
                and (isinstance(selection, bool) or not isinstance(selection, int) or selection < 1)
            ):
                raise ArenaPeriodMigrationError("fixed arena period case has an invalid season value")
            if selection in index_by_value:
                raise ArenaPeriodMigrationError("fixed arena period selector contains duplicate values")
            index_by_value[selection] = index
        if default_index is None:
            raise ArenaPeriodMigrationError("fixed arena period default case is absent")
        value_by_index = tuple(index_by_value)
        for index, case in enumerate(cases):
            replacement = case.get("replacement_case")
            if replacement is None:
                continue
            targets = [
                target for target, candidate in enumerate(cases)
                if candidate.get("name") == replacement
            ]
            if not isinstance(replacement, str) or not replacement or len(targets) != 1:
                raise ArenaPeriodMigrationError("arena period replacement case is absent or invalid")
            target = targets[0]
            if (
                target == index
                or cases[target].get("replacement_case") is not None
                or type(value_by_index[target]) is not int
            ):
                raise ArenaPeriodMigrationError("arena period replacement must be a concrete season")
            index_by_value[value_by_index[index]] = target
        default_index = index_by_value[value_by_index[default_index]]
        timeout_defaults: dict[str, str] = {}
        for timeout_field, option_name in TIMEOUT_OPTIONS.items():
            option = options.get(option_name)
            inputs = option.get("inputs") if isinstance(option, Mapping) else None
            if not isinstance(inputs, list):
                continue
            defaults = [
                item.get("default")
                for item in inputs
                if isinstance(item, Mapping) and item.get("name") == timeout_field
            ]
            if len(defaults) == 1 and type(defaults[0]) in (str, int):
                timeout_defaults[timeout_field] = str(defaults[0])
        selector = options.get(STRATEGY_OPTION, {})
        cases = selector.get("cases", []) if isinstance(selector, Mapping) else []
        names = tuple(case["name"] for case in cases if isinstance(case, Mapping) and isinstance(case.get("name"), str))
        pt_inputs = options.get(EXPECTED_PT_INPUTS, {})
        fields = pt_inputs.get("inputs", []) if isinstance(pt_inputs, Mapping) else []
        return cls(
            index_by_value=index_by_value,
            strategy_names=names,
            nested_pt_fields=tuple(f["name"] for f in fields if isinstance(f, Mapping) and "name" in f),
            value_by_index=value_by_index,
            default_index=default_index,
            timeout_defaults=timeout_defaults,
        )

    def legacy_index(self, value: object) -> int | None:
        if value == "latest":
            return self.index_by_value.get("latest")
        if isinstance(value, str) and value.isascii() and value.isdigit():
            value = int(value)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            return None
        return self.index_by_value.get(value)


@dataclass
class ArenaPeriodMigrationResult:
    changed: bool = False
    legacy_fields_removed: int = 0
    selectors_added: int = 0
    selectors_repaired: int = 0
    selectors_remapped: int = 0
    timeout_defaults_updated: int = 0
    warnings: list[str] = field(default_factory=list)


def _property(value: Mapping[str, Any], name: str) -> str | None:
    folded = name.casefold()
    return next((key for key in value if isinstance(key, str) and key.casefold() == folded), None)


def _nest_strategy_inputs(
    options: MutableSequence[Any],
    *,
    catalog: ArenaPeriodSelectionCatalog,
    previous_catalog: ArenaPeriodSelectionCatalog | None,
    has_period: bool,
) -> bool:
    """Move old sibling inputs into the strategy's saved sub-options once."""
    if not catalog.nested_pt_fields or "first_qualified" not in catalog.strategy_names:
        return False

    def find(items, name):
        return next(
            (item for item in items if isinstance(item, MutableMapping) and item.get(_property(item, "name")) == name),
            None,
        )

    old = find(options, WIN_RATE_INPUTS)
    if old is None:
        return False
    selector = find(options, STRATEGY_OPTION)
    if selector is None:
        if not has_period:
            return False
        selector = {"name": STRATEGY_OPTION, "index": catalog.strategy_names.index("first_qualified")}
        options.insert(options.index(old), selector)
    key = _property(selector, "sub_options") or "sub_options"
    children = selector.get(key)
    if children is None:
        children = selector[key] = []
    if not isinstance(children, MutableSequence):
        return False
    # Older UI versions saved numeric case indices, including the retired shadow case.
    index_key = _property(selector, "index") or "index"
    index = selector.get(index_key)
    if previous_catalog and type(index) is int and 0 <= index < len(previous_catalog.strategy_names):
        name = previous_catalog.strategy_names[index]
        if name == "shadow":
            name = "first_qualified"
        if name in catalog.strategy_names:
            selector[index_key] = catalog.strategy_names.index(name)
    if find(children, WIN_RATE_INPUTS) is None:
        children.append(old)
    data = old.get(_property(old, "data"))
    if find(children, EXPECTED_PT_INPUTS) is None and isinstance(data, Mapping):
        common = {field: data[field] for field in catalog.nested_pt_fields if field in data}
        if common:
            children.append({"name": EXPECTED_PT_INPUTS, "data": common})
    options.remove(old)
    return True


def _migrate_option_list(
    options: MutableSequence[Any],
    *,
    catalog: ArenaPeriodSelectionCatalog,
    previous_catalog: ArenaPeriodSelectionCatalog | None,
    result: ArenaPeriodMigrationResult,
) -> None:
    legacy_values: list[object] = []
    existing_selector: MutableMapping[str, Any] | None = None

    for option in tuple(options):
        if not isinstance(option, MutableMapping):
            continue
        name_key = _property(option, "name")
        if name_key is not None and option.get(name_key) == PERIOD_OPTION_NAME:
            existing_selector = option

        data_key = _property(option, "data")
        data = option.get(data_key) if data_key is not None else None
        if isinstance(data, MutableMapping):
            if previous_catalog is not None:
                for timeout_field, option_name in TIMEOUT_OPTIONS.items():
                    # Only migrate the released default, proved by the old interface.
                    # Later user choices (including 180) remain untouched.
                    if (
                        name_key is not None
                        and option.get(name_key) == option_name
                        and previous_catalog.timeout_defaults.get(timeout_field) == "180"
                        and catalog.timeout_defaults.get(timeout_field) == "300"
                        and type(data.get(timeout_field)) in (str, int)
                        and str(data[timeout_field]) == "180"
                    ):
                        data[timeout_field] = "300" if isinstance(data[timeout_field], str) else 300
                        result.changed = True
                        result.timeout_defaults_updated += 1
            for legacy_field in LEGACY_SEASON_FIELDS:
                if legacy_field in data:
                    legacy_values.append(data.pop(legacy_field))
                    result.changed = True
                    result.legacy_fields_removed += 1

        sub_options_key = _property(option, "sub_options")
        sub_options = option.get(sub_options_key) if sub_options_key is not None else None
        if isinstance(sub_options, MutableSequence):
            _migrate_option_list(
                sub_options,
                catalog=catalog,
                previous_catalog=previous_catalog,
                result=result,
            )

    if _nest_strategy_inputs(
        options, catalog=catalog, previous_catalog=previous_catalog,
        has_period=existing_selector is not None or bool(legacy_values),
    ):
        result.changed = True

    if existing_selector is None and not legacy_values:
        return

    migrated_indices = [catalog.legacy_index(value) for value in legacy_values]
    valid_indices = {index for index in migrated_indices if index is not None}
    if not legacy_values:
        migrated_index = catalog.default_index
    elif any(index is None for index in migrated_indices) or len(valid_indices) != 1:
        migrated_index = catalog.default_index
        result.warnings.append(
            f"旧期数值 {legacy_values!r} 无法唯一映射到固定目录，已回退到目录最新"
        )
    else:
        migrated_index = valid_indices.pop()

    if existing_selector is None:
        options.insert(0, {"name": PERIOD_OPTION_NAME, "index": migrated_index})
        result.changed = True
        result.selectors_added += 1
        return

    index_key = _property(existing_selector, "index") or "index"
    current_index = existing_selector.get(index_key)
    if previous_catalog is not None:
        if (
            isinstance(current_index, bool)
            or not isinstance(current_index, int)
            or not 0 <= current_index < len(previous_catalog.value_by_index)
        ):
            existing_selector[index_key] = migrated_index
            result.changed = True
            result.selectors_repaired += 1
            result.warnings.append("旧竞技场期数选择索引无效，已修复")
            return
        previous_value = previous_catalog.value_by_index[current_index]
        remapped_index = catalog.index_by_value.get(previous_value)
        if remapped_index is None:
            remapped_index = catalog.default_index
            result.warnings.append(
                f"旧竞技场期数 {previous_value!r} 已不受支持，已回退到目录最新"
            )
        if remapped_index != current_index:
            existing_selector[index_key] = remapped_index
            result.changed = True
            result.selectors_remapped += 1
        return

    if (
        isinstance(current_index, bool)
        or not isinstance(current_index, int)
        or not 0 <= current_index < len(catalog.value_by_index)
    ):
        existing_selector[index_key] = migrated_index
        result.changed = True
        result.selectors_repaired += 1
        result.warnings.append("已用旧期数修复无效的竞技场期数选择索引")
        return

    remapped_index = catalog.index_by_value[catalog.value_by_index[current_index]]
    if remapped_index != current_index:
        existing_selector[index_key] = remapped_index
        result.changed = True
        result.selectors_remapped += 1


def migrate_instance_value(
    value: MutableMapping[str, Any],
    *,
    catalog: ArenaPeriodSelectionCatalog,
    previous_catalog: ArenaPeriodSelectionCatalog | None = None,
) -> ArenaPeriodMigrationResult:
    """Migrate every nested Maa option list while preserving unrelated settings."""

    result = ArenaPeriodMigrationResult()

    def visit(node: object) -> None:
        if isinstance(node, MutableMapping):
            for key, child in tuple(node.items()):
                if isinstance(child, MutableSequence) and key.casefold() in {"option", "sub_options"}:
                    _migrate_option_list(
                        child,
                        catalog=catalog,
                        previous_catalog=previous_catalog,
                        result=result,
                    )
                elif isinstance(child, (MutableMapping, MutableSequence)):
                    visit(child)
        elif isinstance(node, MutableSequence):
            for child in tuple(node):
                visit(child)

    visit(value)
    return result


def _atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def migrate_instance_file(
    path: str | Path,
    *,
    catalog: ArenaPeriodSelectionCatalog,
    previous_catalog: ArenaPeriodSelectionCatalog | None = None,
) -> ArenaPeriodMigrationResult:
    instance_path = Path(path)
    try:
        value = json.loads(instance_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as error:
        raise ArenaPeriodMigrationError(f"实例配置无法读取或不是有效 JSON：{instance_path}") from error
    if not isinstance(value, MutableMapping):
        raise ArenaPeriodMigrationError(f"实例配置根结构不是对象：{instance_path}")
    result = migrate_instance_value(
        value,
        catalog=catalog,
        previous_catalog=previous_catalog,
    )
    if result.changed:
        try:
            _atomic_write_json(instance_path, value)
        except OSError as error:
            raise ArenaPeriodMigrationError(f"实例配置迁移结果无法写入：{instance_path}") from error
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instances-dir", required=True, type=Path)
    parser.add_argument("--interface", required=True, type=Path)
    parser.add_argument("--previous-interface", type=Path)
    args = parser.parse_args()

    try:
        interface = json.loads(args.interface.read_text(encoding="utf-8-sig"))
        if not isinstance(interface, Mapping):
            raise ArenaPeriodMigrationError("interface root is not an object")
        catalog = ArenaPeriodSelectionCatalog.from_interface(interface)
        previous_catalog = None
        if args.previous_interface is not None:
            previous_interface = json.loads(
                args.previous_interface.read_text(encoding="utf-8-sig")
            )
            if not isinstance(previous_interface, Mapping):
                raise ArenaPeriodMigrationError("previous interface root is not an object")
            previous_catalog = ArenaPeriodSelectionCatalog.from_interface(previous_interface)
        reports = []
        if args.instances_dir.is_dir():
            for path in sorted(args.instances_dir.glob("*.json")):
                result = migrate_instance_file(
                    path,
                    catalog=catalog,
                    previous_catalog=previous_catalog,
                )
                reports.append(
                    {
                        "path": path.name,
                        "changed": result.changed,
                        "legacy_fields_removed": result.legacy_fields_removed,
                        "selectors_added": result.selectors_added,
                        "selectors_repaired": result.selectors_repaired,
                        "selectors_remapped": result.selectors_remapped,
                        "timeout_defaults_updated": result.timeout_defaults_updated,
                        "warnings": result.warnings,
                    }
                )
        print(json.dumps({"schema_version": 1, "instances": reports}, ensure_ascii=False))
    except (OSError, json.JSONDecodeError, ArenaPeriodMigrationError) as error:
        parser.exit(2, f"竞技场期数配置迁移失败：{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

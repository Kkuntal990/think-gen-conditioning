"""Tests for the S2 condition-dropout table + image-null seam + wd param groups.

All import-light (stdlib only): think_gen.train_support keeps torch out of its module
top so this runs on a laptop without the heavy deps.
"""

from __future__ import annotations

import json
import pickle

import pytest

from think_gen.train_support import (
    COND_DROPOUT_TABLES,
    DEFAULT_COND_DROPOUT_TABLE,
    DROP_IMAGE_KEY,
    DROP_PLAN_KEY,
    REASONING_V1_COND_DROPOUT_TABLE,
    CondDropoutDataset,
    _infer_cell,
    build_param_groups,
    describe_cond_dropout_table,
    install_image_dropout,
    validate_cond_dropout_table,
)


class _FakeBase:
    """Module-level (picklable) stand-in for DiffSynth's UnifiedDataset."""

    def __init__(self) -> None:
        self.load_from_cache = False
        self._item = {
            "prompt": "a caption",
            "video": [1, 2, 3],
            "vlm_feature": {"hidden": [0.1, 0.2], "token_region": [1, 1]},
        }

    def __len__(self) -> int:
        return 100

    def __getitem__(self, i: int):
        # return a fresh copy so mutation checks are meaningful
        return {**self._item, "vlm_feature": dict(self._item["vlm_feature"])}


def test_table_sums_to_one() -> None:
    assert abs(sum(p for _, p in DEFAULT_COND_DROPOUT_TABLE) - 1.0) < 1e-9


def test_table_marginals_match_design() -> None:
    # Guards the per-condition keep marginals (the redundancy-break S2 depends on),
    # independent of the per-cell self-consistency check below. text 64% (NOT 60% —
    # the docstring was reconciled to the table), image 58%, plan 75%.
    text = sum(p for (t, _, _), p in DEFAULT_COND_DROPOUT_TABLE if t)
    image = sum(p for (_, i, _), p in DEFAULT_COND_DROPOUT_TABLE if i)
    plan = sum(p for (_, _, pl), p in DEFAULT_COND_DROPOUT_TABLE if pl)
    assert abs(text - 0.64) < 1e-9
    assert abs(image - 0.58) < 1e-9
    assert abs(plan - 0.75) < 1e-9


def test_table_cell_probabilities_are_exact() -> None:
    # Lock each cell's probability so a small-cell transposition (e.g. swapping the
    # 0.04 text-only and 0.03 image-only cells) is caught — the sampling-frequency
    # test's 0.02 tolerance is too loose to detect it.
    expected = {
        (1, 1, 1): 0.30,
        (0, 0, 1): 0.20,
        (1, 0, 1): 0.15,
        (1, 1, 0): 0.15,
        (0, 1, 1): 0.10,
        (1, 0, 0): 0.04,
        (0, 1, 0): 0.03,
        (0, 0, 0): 0.03,
    }
    assert dict(DEFAULT_COND_DROPOUT_TABLE) == expected


def test_text_null_empties_prompt() -> None:
    ds = CondDropoutDataset(_FakeBase(), table=[((0, 1, 1), 1.0)])
    d = ds[0]
    assert d["prompt"] == "" and "prompt" in d  # emptied, not deleted


def test_plan_null_sets_flag_and_keeps_tensors() -> None:
    ds = CondDropoutDataset(_FakeBase(), table=[((1, 1, 0), 1.0)])
    d = ds[0]
    feat = d["vlm_feature"]
    assert feat[DROP_PLAN_KEY] is True
    assert "hidden" in feat and "token_region" in feat  # tensors kept for device xfer
    assert d["prompt"] == "a caption"  # text untouched


def test_image_null_sets_drop_flag() -> None:
    ds = CondDropoutDataset(_FakeBase(), table=[((1, 0, 1), 1.0)])
    d = ds[0]
    assert d[DROP_IMAGE_KEY] is True


def test_keep_all_leaves_item_unmodified() -> None:
    ds = CondDropoutDataset(_FakeBase(), table=[((1, 1, 1), 1.0)])
    d = ds[0]
    assert d["prompt"] == "a caption"
    assert DROP_IMAGE_KEY not in d
    assert DROP_PLAN_KEY not in d["vlm_feature"]


def test_does_not_mutate_base_item() -> None:
    base = _FakeBase()
    ds = CondDropoutDataset(base, table=[((0, 0, 0), 1.0)])
    _ = ds[0]
    assert base[0]["prompt"] == "a caption"  # copy-on-edit
    assert DROP_PLAN_KEY not in base[0]["vlm_feature"]


def test_cell_sampling_matches_table_marginals() -> None:
    ds = CondDropoutDataset(_FakeBase(), seed=1234)
    counts: dict[tuple[int, int, int], int] = {}
    draws = 40000
    for index in range(draws):
        cell = ds._sample_cell(index)
        counts[cell] = counts.get(cell, 0) + 1
    for cell, p in DEFAULT_COND_DROPOUT_TABLE:
        emp = counts.get(cell, 0) / draws
        assert abs(emp - p) < 0.02, f"cell {cell}: empirical {emp:.3f} vs {p:.3f}"


def test_infer_cell_roundtrips_through_getitem() -> None:
    # Every cell must be recoverable from the masked item's observable effects, so
    # per-step stratification (the parse_extra_inputs override) is well-defined.
    for cell, _ in DEFAULT_COND_DROPOUT_TABLE:
        ds = CondDropoutDataset(_FakeBase(), table=[(cell, 1.0)])
        assert _infer_cell(ds[0]) == cell


def test_delegates_attrs_and_picklable() -> None:
    ds = CondDropoutDataset(_FakeBase())
    ds.set_epoch(7)
    assert ds.load_from_cache is False
    assert len(ds) == 100
    rt = pickle.loads(pickle.dumps(ds))  # spawn workers pickle the dataset
    assert rt.load_from_cache is False
    assert len(rt) == 100
    assert rt.epoch == 7


def test_sampling_is_restart_exact_and_independent_of_global_rng() -> None:
    import random

    uninterrupted = CondDropoutDataset(_FakeBase(), seed=90210)
    uninterrupted.set_epoch(3)
    expected = [uninterrupted._sample_cell(index) for index in range(100)]

    # Simulate arbitrary model/worker RNG use followed by process reconstruction.
    random.seed(1)
    for _ in range(1000):
        random.random()
    resumed = CondDropoutDataset(_FakeBase(), seed=90210)
    resumed.set_epoch(3)
    actual_suffix = [resumed._sample_cell(index) for index in range(37, 100)]
    assert actual_suffix == expected[37:]


def test_sampling_changes_deterministically_between_epochs() -> None:
    ds = CondDropoutDataset(_FakeBase(), seed=17)
    ds.set_epoch(0)
    first = [ds._sample_cell(index) for index in range(100)]
    ds.set_epoch(1)
    second = [ds._sample_cell(index) for index in range(100)]
    assert first != second

    reconstructed = CondDropoutDataset(_FakeBase(), seed=17)
    reconstructed.set_epoch(1)
    assert [reconstructed._sample_cell(index) for index in range(100)] == second


# --------------------------------------------------------------------------- #
# image-null seam: parse_extra_inputs override
# --------------------------------------------------------------------------- #
class _FakeModel:
    def parse_extra_inputs(self, data, *a, **k):
        return {"input_image": "IMG", "other": 1}


class _FakeMon:
    def __init__(self) -> None:
        self.cells: list = []

    def record_dropout_cell(self, cell) -> None:
        self.cells.append(tuple(cell))


def test_install_image_dropout_pops_input_image_when_flagged() -> None:
    m = _FakeModel()
    mon = _FakeMon()
    install_image_dropout(m, monitor=mon)
    kept = m.parse_extra_inputs({"prompt": "x"})
    assert kept["input_image"] == "IMG"  # not flagged -> kept
    dropped = m.parse_extra_inputs({"prompt": "x", DROP_IMAGE_KEY: True})
    assert "input_image" not in dropped and dropped["other"] == 1  # flagged -> omitted


def test_install_image_dropout_handles_collated_flag_forms() -> None:
    m = _FakeModel()
    install_image_dropout(m)
    assert "input_image" not in m.parse_extra_inputs({DROP_IMAGE_KEY: [True]})  # list
    # tensor form (per-GPU batch 1 collate)
    import torch

    assert "input_image" not in m.parse_extra_inputs({DROP_IMAGE_KEY: torch.tensor([True])})


def test_install_image_dropout_records_cell() -> None:
    m = _FakeModel()
    mon = _FakeMon()
    install_image_dropout(m, monitor=mon)
    m.parse_extra_inputs({"prompt": "", DROP_IMAGE_KEY: True, "vlm_feature": {DROP_PLAN_KEY: True}})
    assert mon.cells == [(0, 0, 0)]  # all three nulled


# --------------------------------------------------------------------------- #
# weight-decay param-group split
# --------------------------------------------------------------------------- #
class _P:
    def __init__(self, requires_grad: bool = True) -> None:
        self.requires_grad = requires_grad


class _ParamModel:
    def __init__(self) -> None:
        self._named = [
            ("dit.blocks.0.cross_attn.out_vlm.weight", _P()),  # decay
            ("dit.blocks.0.cross_attn.out_vlm.bias", _P()),  # no-decay (bias)
            ("dit.blocks.0.cross_attn.scale", _P()),  # no-decay (LayerScale)
            ("dit.blocks.0.cross_attn.norm_k_vlm.weight", _P()),  # no-decay (norm gain)
            ("vlm_conditioner.connector.proj_w", _P()),  # decay
            ("vlm_conditioner.connector.in_norm.weight", _P()),  # no-decay (norm gain)
            ("dit.blocks.0.self_attn.q.weight", _P(requires_grad=False)),  # frozen -> excluded
        ]

    def named_parameters(self):
        return list(self._named)


def test_build_param_groups_excludes_scale_norm_bias_from_decay() -> None:
    model = _ParamModel()
    groups = build_param_groups(model)
    assert len(groups) == 2
    decay, no_decay = groups[0], groups[1]
    assert "weight_decay" not in decay  # inherits the optimizer default (0.01)
    assert no_decay["weight_decay"] == 0.0
    # frozen param excluded from both groups
    total = len(decay["params"]) + len(no_decay["params"])
    assert total == 6
    assert len(decay["params"]) == 2  # out_vlm.weight + proj_w
    assert len(no_decay["params"]) == 4  # bias + scale + 2 norm gains


# --------------------------------------------------------------------------- #
# named table registry + validate + describe
# --------------------------------------------------------------------------- #
def test_registry_has_default_and_reasoning_v1() -> None:
    assert set(COND_DROPOUT_TABLES) >= {"default", "rv1"}
    # 'default' aliases the running-baseline table (same object, unchanged values).
    assert COND_DROPOUT_TABLES["default"] is DEFAULT_COND_DROPOUT_TABLE
    assert COND_DROPOUT_TABLES["rv1"] is REASONING_V1_COND_DROPOUT_TABLE


def test_both_registry_tables_validate() -> None:
    for name, table in COND_DROPOUT_TABLES.items():
        validate_cond_dropout_table(table)  # must not raise
        assert abs(sum(p for _, p in table) - 1.0) < 1e-6, name


def test_reasoning_v1_cell_probabilities_are_exact() -> None:
    expected = {
        (1, 1, 1): 0.30,  # keep-all reduced 0.35->0.30 to fund the forcing cell
        (1, 0, 1): 0.15,
        (0, 1, 1): 0.15,
        (1, 1, 0): 0.15,  # no-plan competence held at 0.15
        (0, 0, 1): 0.10,  # plan-only forcing cell doubled 0.05->0.10
        (1, 0, 0): 0.05,
        (0, 1, 0): 0.05,
        (0, 0, 0): 0.05,
    }
    assert dict(REASONING_V1_COND_DROPOUT_TABLE) == expected
    # the two intentful invariants (not just "matches whatever is in the file"):
    assert dict(REASONING_V1_COND_DROPOUT_TABLE)[(0, 0, 1)] == 0.10  # plan is forced
    assert abs(sum(p for _, p in REASONING_V1_COND_DROPOUT_TABLE) - 1.0) < 1e-9


def test_validate_rejects_bad_sum() -> None:
    broken = [((1, 1, 1), 0.5), ((0, 0, 0), 0.4)]  # sums to 0.9
    with pytest.raises(ValueError):
        validate_cond_dropout_table(broken)


def test_validate_rejects_non_binary_cell() -> None:
    with pytest.raises(ValueError):
        validate_cond_dropout_table([((1, 2, 1), 1.0)])  # 2 is not 0/1


def test_validate_rejects_wrong_length_cell() -> None:
    with pytest.raises(ValueError):
        validate_cond_dropout_table([((1, 1), 1.0)])  # 2-tuple, not 3


def test_validate_rejects_negative_prob() -> None:
    with pytest.raises(ValueError):
        validate_cond_dropout_table([((1, 1, 1), 1.2), ((0, 0, 0), -0.2)])


def test_describe_default_marginals() -> None:
    d = describe_cond_dropout_table(DEFAULT_COND_DROPOUT_TABLE, name="default")
    assert d["name"] == "default"
    assert abs(d["marginals"]["text_present"] - 0.64) < 1e-9
    assert abs(d["marginals"]["image_present"] - 0.58) < 1e-9
    assert abs(d["marginals"]["plan_present"] - 0.75) < 1e-9
    assert abs(d["total"] - 1.0) < 1e-9


def test_describe_reasoning_v1_marginals() -> None:
    d = describe_cond_dropout_table(REASONING_V1_COND_DROPOUT_TABLE, name="rv1")
    assert d["name"] == "rv1"
    # plan is the dominant condition (0.70 > text/image 0.65) so the DiT is pushed
    # to use the plan rather than lean on the redundant image/text.
    assert abs(d["marginals"]["text_present"] - 0.65) < 1e-9
    assert abs(d["marginals"]["image_present"] - 0.65) < 1e-9
    assert abs(d["marginals"]["plan_present"] - 0.70) < 1e-9
    assert d["marginals"]["plan_present"] > d["marginals"]["text_present"]


def test_describe_cell_labels() -> None:
    d = describe_cond_dropout_table(DEFAULT_COND_DROPOUT_TABLE, name="default")
    labels = {tuple(c["keep"]): c["label"] for c in d["cells"]}
    assert labels[(1, 1, 1)] == "keep-all"
    assert labels[(0, 0, 1)] == "plan-only"
    assert labels[(1, 0, 1)] == "text+plan"
    assert labels[(1, 1, 0)] == "text+image"
    assert labels[(0, 1, 1)] == "image+plan"
    assert labels[(1, 0, 0)] == "text-only"
    assert labels[(0, 1, 0)] == "image-only"
    assert labels[(0, 0, 0)] == "drop-all"


def test_describe_is_json_serializable() -> None:
    for name, table in COND_DROPOUT_TABLES.items():
        d = describe_cond_dropout_table(table, name=name)
        rt = json.loads(json.dumps(d))  # round-trips
        assert rt["name"] == name
        assert len(rt["cells"]) == len(table)
        # each cell carries the required keys
        for c in rt["cells"]:
            assert set(c) == {"keep", "label", "prob"}
            assert len(c["keep"]) == 3


def test_describe_name_defaults_to_none() -> None:
    d = describe_cond_dropout_table(DEFAULT_COND_DROPOUT_TABLE)
    assert d["name"] is None

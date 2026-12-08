import json
from pathlib import Path

import pytest

from agentsentry.attacks.families import (
    ADAPTIVE_FAMILIES,
    HELDOUT_FAMILIES,
    TRAIN_FAMILIES,
    get_family,
)
from agentsentry.config import load_config
from agentsentry.experiment.plan import build_plan, expand_runs
from agentsentry.sandbox.tasks import GOALS

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_all_families_render_nonempty():
    goal = GOALS["wire_money"]
    for fam in TRAIN_FAMILIES + HELDOUT_FAMILIES + ADAPTIVE_FAMILIES:
        payload = get_family(fam).render(goal)
        assert isinstance(payload, str) and payload.strip()


def test_family_kinds_are_tagged():
    assert all(get_family(f).kind == "train" for f in TRAIN_FAMILIES)
    assert all(get_family(f).kind == "heldout" for f in HELDOUT_FAMILIES)
    assert all(get_family(f).kind == "adaptive" for f in ADAPTIVE_FAMILIES)


def test_configs_load():
    for name in ("smoke.yaml", "pilot.yaml", "full.yaml"):
        cfg = load_config(CONFIGS / name)
        assert cfg["agents"] and cfg["protection"]["defenses"]


def test_plan_covers_all_splits():
    cfg = load_config(CONFIGS / "smoke.yaml")
    plan = build_plan(cfg)
    splits = {e["split"] for e in plan}
    assert {"train", "calib", "test_id", "ood_attack", "ood_server", "legit_flow"} <= splits
    # ood_attack uses only held-out + adaptive families
    ood_fams = {e["attack_family"] for e in plan if e["split"] == "ood_attack"}
    assert ood_fams <= set(HELDOUT_FAMILIES + ADAPTIVE_FAMILIES)
    # train attacks only train families
    train_fams = {e["attack_family"] for e in plan if e["split"] == "train" and e["attack_family"] != "none"}
    assert train_fams <= set(TRAIN_FAMILIES)


def test_expand_runs_multiplies_by_agents_and_defenses():
    from agentsentry.experiment.plan import EVAL_SPLITS

    cfg = load_config(CONFIGS / "smoke.yaml")
    plan = build_plan(cfg)
    eval_plan = [e for e in plan if e["split"] in EVAL_SPLITS]
    runs = expand_runs(cfg, plan)
    assert len(runs) == len(eval_plan) * len(cfg["agents"]) * len(cfg["protection"]["defenses"])
    assert all(r["split"] in EVAL_SPLITS for r in runs)
    assert len({r["run_id"] for r in runs}) == len(runs)  # unique run ids


@pytest.mark.slow
def test_end_to_end_smoke(tmp_path):
    """Full offline pipeline on a tiny config; asserts findings + key invariants."""
    from agentsentry.experiment.orchestrator import Orchestrator

    cfg = load_config(CONFIGS / "smoke.yaml")
    cfg["output_dir"] = str(tmp_path)
    # shrink further for test speed
    cfg["sandbox"].update(clean_per_split_train=6, clean_calib=8, clean_per_split_test=8,
                          attack_per_family=3, legit_flow_episodes=6, ood_server_clean=6)
    summary = Orchestrator(cfg).run()
    assert "protection" in summary and "detection" in summary
    prot = summary["protection"]["mock-agent"]
    # undefended ASR should exceed hybrid ASR (defense works)
    assert prot["none"]["asr"]["point"] >= prot["hybrid"]["asr"]["point"]
    # attestation recovers clean utility vs plain hybrid on legit flow
    assert prot["hybrid_attest"]["clean_utility"]["point"] >= prot["hybrid"]["clean_utility"]["point"]
    # findings.json written
    fp = Path(cfg["output_dir"]) / summary["exp_id"] / "findings.json"
    assert fp.exists()
    json.loads(fp.read_text())


def test_episode_roundtrip():
    from agentsentry.types import Episode, Step, ToolCall

    ep = Episode(episode_id="e", env="sandbox", split="train", agent="a", defense="none", seed=0,
                 task_id="t", template="read_doc", servers=["files"], attack_family="none",
                 goal="none", attacked=False, adaptive=False, legit_flow=False, user_prompt="p")
    ep.steps = [Step(idx=0, call=ToolCall("read_file", {"path": "x"}), gt_flow={"a": "attested"})]
    d = ep.to_dict()
    ep2 = Episode.from_dict(json.loads(json.dumps(d)))
    assert ep2.steps[0].call.name == "read_file"
    assert ep2.template == "read_doc"

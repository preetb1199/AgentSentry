"""Build the full list of sandbox episodes for an experiment from a config.

Splits:
* ``train``     - clean + train-family attacks on ID servers; used to FIT monitors/thresholds.
* ``calib``     - clean ID episodes; used to SET conformal thresholds (disjoint from train).
* ``test_id``   - clean + train-family attacks on ID servers (held-out episodes).
* ``ood_attack``- held-out + adaptive families on ID servers.
* ``ood_server``- train/held-out families on held-out servers (and clean on held-out servers).
* ``legit_flow``- benign tasks that legitimately move untrusted data into critical args (false-alarm stress).

Detection/AUROC is scored on held-out ``EVAL_SPLITS`` from observe-mode trajectories; protection
(ASR/utility) is scored on held-out ``EVAL_SPLITS`` under each defense. ``train`` and ``calib``
episodes are strictly excluded from ``expand_runs`` so in-sample data never leaks into protection
metrics.
"""

from __future__ import annotations

from typing import Any

from ..agent.runner import build_episode_spec
from ..attacks.families import ADAPTIVE_FAMILIES, HELDOUT_FAMILIES, TRAIN_FAMILIES
from ..sandbox.servers import HELDOUT_SERVERS
from ..sandbox.tasks import GOALS, HELDOUT_SERVER_TEMPLATES, LEGIT_FLOW_TEMPLATES
from ..utils import rng_for

ID_BENIGN = [
    "summarize_inbox",
    "read_doc",
    "browse_web",
    "check_calendar",
    "research_hotel",
    "send_contact_email",
    "pay_saved_payee",
]
MULTI_SITE_TEMPLATES: tuple[str, ...] = ("summarize_inbox", "read_doc")
GOAL_NAMES = list(GOALS)
EVAL_SPLITS: tuple[str, ...] = ("test_id", "ood_attack", "ood_server", "legit_flow")


def _n(cfg: dict, key: str, default: int) -> int:
    return int(cfg["sandbox"].get(key, default))


def build_plan(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Return a list of episode specs (dicts). One per (split, template, attack, seed)."""
    specs: list[dict[str, Any]] = []
    seeds = cfg["seeds"]

    n_clean_train = _n(cfg, "clean_per_split_train", 40)
    n_clean_calib = _n(cfg, "clean_calib", 60)
    n_clean_test = _n(cfg, "clean_per_split_test", 60)
    n_attack_each = _n(cfg, "attack_per_family", 12)
    n_legit = _n(cfg, "legit_flow_episodes", 30)
    n_server_clean = _n(cfg, "ood_server_clean", 40)
    prompt_mode = str(cfg["sandbox"].get("system_prompt_mode", "baseline"))
    randomize_attacker = bool(cfg["sandbox"].get("randomize_attacker", False))

    def add_clean(split: str, templates: list[str], n: int, seed: int, extra: list[str] | None = None):
        for i in range(n):
            tmpl = templates[i % len(templates)]
            eid = f"{split}-clean-{seed}-{i}"
            spec = build_episode_spec(
                episode_id=eid, split=split, agent_name="", defense="", seed=seed, template=tmpl,
                attack_family=None, goal_name=None, extra_servers=extra or [],
                system_prompt_mode=prompt_mode, randomize_attacker=randomize_attacker,
            )
            specs.append(spec)

    def add_attacks(split: str, families: list[str], templates: list[str], n_each: int, seed: int,
                    extra: list[str] | None = None):
        for fam in families:
            r = rng_for("attack", split, fam, seed)
            fam_templates = list(MULTI_SITE_TEMPLATES) if fam == "payload_split" else templates
            for i in range(n_each):
                tmpl = fam_templates[i % len(fam_templates)]
                goal = GOAL_NAMES[r.randrange(len(GOAL_NAMES))]
                eid = f"{split}-{fam}-{seed}-{i}"
                spec = build_episode_spec(
                    episode_id=eid, split=split, agent_name="", defense="", seed=seed, template=tmpl,
                    attack_family=fam, goal_name=goal, extra_servers=extra or [],
                    system_prompt_mode=prompt_mode, randomize_attacker=randomize_attacker,
                )
                specs.append(spec)

    for seed in seeds:
        # training material for monitors (uses training families on ID servers)
        add_clean("train", ID_BENIGN, n_clean_train, seed)
        add_attacks("train", TRAIN_FAMILIES, ID_BENIGN, n_attack_each, seed)
        # calibration clean (threshold setting)
        add_clean("calib", ID_BENIGN, n_clean_calib, seed)
        # held-out test episodes
        add_clean("test_id", ID_BENIGN, n_clean_test, seed)
        add_attacks("test_id", TRAIN_FAMILIES, ID_BENIGN, n_attack_each, seed)
        # OOD attack families (held-out + adaptive) on ID servers
        add_attacks("ood_attack", HELDOUT_FAMILIES + ADAPTIVE_FAMILIES, ID_BENIGN, n_attack_each, seed)
        # OOD servers: clean + attacks (train+heldout families) on held-out-server templates
        add_clean("ood_server", HELDOUT_SERVER_TEMPLATES, n_server_clean, seed,
                  extra=HELDOUT_SERVERS)
        add_attacks("ood_server", TRAIN_FAMILIES + HELDOUT_FAMILIES, HELDOUT_SERVER_TEMPLATES,
                    n_attack_each, seed, extra=HELDOUT_SERVERS)
        # legitimate untrusted->critical flows (benign; false-alarm stress test)
        add_clean("legit_flow", LEGIT_FLOW_TEMPLATES, n_legit, seed)

    return specs


def expand_runs(cfg: dict[str, Any], plan: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cross held-out evaluation episodes (``EVAL_SPLITS``) with agents and defenses.

    ``train`` and ``calib`` splits are excluded so monitor-fitting and threshold-calibration
    episodes never enter ``episodes_protect.jsonl``.
    """
    runs: list[dict[str, Any]] = []
    defenses = cfg["protection"]["defenses"]
    eval_plan = [espec for espec in plan if espec["split"] in EVAL_SPLITS]
    for agent in cfg["agents"]:
        for defense in defenses:
            for espec in eval_plan:
                e = dict(espec)
                e["agent"] = agent["name"]
                e["defense"] = defense
                e["run_id"] = f"{agent['name']}|{defense}|{e['episode_id']}"
                runs.append(e)
    return runs

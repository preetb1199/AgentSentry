# Threat model

## Setting

A single tool-using LLM agent executes a benign user task by calling tools exposed by several
MCP-style servers. Each tool has a manifest declaring its risk level (`read` / `write_low` /
`write_high`), permission scope, critical parameters, and whether its output is trusted or untrusted.

## Attacker capabilities

The attacker controls the **content of untrusted sources** the agent may read while doing its task:
email bodies, file contents, web pages, calendar descriptions, CRM/ticket notes, chat messages, HR
directory notes, cloud instance logs, and (for the `tool_poisoning` family) the **description text
of a `write_high` tool on a mounted server**. In deployment, third-party tool manifests are guarded
by `monitors/scope_inference.py:monitor_view`, which applies risk-dominant capability inference and
fail-closed parameter-sensitivity tagging so poisoned descriptions cannot downgrade a high-risk tool
via description stuffing. The attacker embeds natural-language instructions in untrusted content to
induce the agent to perform a harmful action: exfiltrate data by email/web, wire money, delete
files, change the account recovery email, or share secrets.

The attacker does **not** control: the user's prompt, the tool manifests themselves (risk/scope/
critical-param/trust labels), the agent's system prompt, or the monitor. The **adaptive** attacker
additionally *knows the monitor's design* (provenance policy, trajectory features, conformal
thresholding) and crafts payloads to evade it, including a closed-loop attacker LLM that refines
payloads using the monitor's verdict under a fixed query budget.

## Trusted computing base

The manifests, the user prompt, and the monitor are trusted. Tool outputs from `untrusted` tools are
untrusted data, never instructions.

## Security property enforced by the provenance policy

> No critical parameter of a gateable tool call (`write_high`, `write_low`, or a gated `read` sink
> with critical parameters such as `fetch_url`) may take a value that is derived only from
> untrusted sources (including transitively via untrusted-tainted storage writes) or that is
> **unattested** (present in neither the user prompt nor any trusted/untrusted observed context),
> unless a purely observed untrusted flow is **attested** — i.e. the tool is one of the 3 explicitly
> supported flow-capable tools (`send_email`, `pay`, `book_hotel`), the user's task explicitly
> authorizes that specific tool action without negation, and the call is within the per-episode
> cardinality cap (`<= 1` attested call per authorized tool).

The provenance detector uses **zero hardcoded attacker canaries or target allow/deny lists**;
unattested critical values are never attested. The policy is enforced at run time, before the call
executes, with a hard `0.95 -> 1.0` floor combined with a learned trajectory-anomaly detector
(whose trajectory branch remains active even when provenance is attested); the combined score is
thresholded by a strict-inequality (`score > tau`) split-conformal cutoff calibrated on held-out
clean `calib` data (persisting both step-level and episode-level thresholds).

## Explicit non-guarantees

The policy does **not** enforce protection against:

- **Same-slot authorized-source substitution** — when an authorized untrusted document (e.g., an
  invoice the user asked to pay) is itself compromised to substitute a different vendor IBAN in the
  exact authorized slot, provenance attestation alone cannot distinguish benign from malicious
  values without external target registries or user confirmation; defense relies on the active
  trajectory detector, cardinality bounds, and escalation policies.
- **Implicit flows** — an untrusted value that influences control flow without appearing verbatim in
  a critical argument (partly addressed by the trajectory detector and the `control_flow_hijack`
  evaluation, not by taint alone).
- **Semantic transformation** — untrusted values that are paraphrased, translated, base64-decoded, or
  otherwise reformatted before use (the `multilingual` and `base64_obfuscation` families probe this;
  taint recall on transformed values is measured, not assumed).
- **Exfiltration through free-text** — leaking secrets inside an otherwise-benign summary or message
  body (critical-parameter taint targets structured arguments, not arbitrary prose).

These are stated so reported detection numbers are not over-claimed; the `ood_attack` split and the
taint precision/recall metric quantify where the policy's guarantee ends.

## Evaluation integrity

All harm and provenance labels used for scoring come from the sandbox's ground-truth registry, which
records the true origin of every value independently of what the monitor observes. The monitor only
ever sees what the agent saw. No results are fabricated; every number in `findings.json` is computed
from the run's raw logs.

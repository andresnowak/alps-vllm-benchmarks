from __future__ import annotations

import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import loop_config
import tune_fused_moe

import harness

PROPOSAL = {"model_profile": "chonk-fp8", "scenario": "min-nodes-1+moe-triton", "suite": "benchmarks/standard.tsv",
            "hypothesis": "EP4 baseline", "target": "general", "kind": "benchmark", "by": "agent"}


class Base(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.slurm = {"sacct": "COMPLETED", "squeue": ""}
        self.jobs = iter(range(777, 800))
        for name, value in {"LEDGER": self.temp / "ledger.jsonl", "completed_runs": dict, "RESULTS": self.temp / "results",
                            "run": self.fake_run, "run_of_job": lambda job: None, "job_event": lambda job: None}.items():
            self.enterContext(mock.patch.object(harness, name, value))
        self.enterContext(mock.patch.object(harness.loop_config, "PATH", self.temp / "config.json"))

    def fake_run(self, command: list[str]) -> str:
        if command[0] in ("sacct", "squeue"):
            return self.slurm[command[0]]
        self.submitted = command
        return f"Submitted batch job {next(self.jobs)}"

    def propose(self, **changes: object) -> str:
        with mock.patch("builtins.print"):
            harness.propose(argparse.Namespace(command="propose", **{**PROPOSAL, "nodes": None, "parent": None, "rerun": False, **changes}))
        return f"e{len(harness.experiments()):04d}"

    def state(self, experiment: str) -> dict:
        return harness.experiments()[experiment]


class HarnessTests(Base):
    def test_a_checked_proposal_is_queued_and_a_dry_tick_submits_nothing(self) -> None:
        experiment = self.propose()
        with mock.patch("builtins.print") as printed:
            harness.tick(submit=False)
        self.assertEqual(self.state(experiment)["state"], "queued")
        self.assertEqual(self.state(experiment)["nodes"], 1)
        self.assertIn("would submit", printed.call_args.args[0])

    def test_submitting_records_the_job(self) -> None:
        experiment = self.propose()
        harness.tick(submit=True)
        self.assertEqual((self.state(experiment)["state"], self.state(experiment)["job"]), ("submitted", "777"))
        self.assertIn("--benchmark-suite", self.submitted)

    def test_large_jobs_wait_for_approval(self) -> None:
        large = self.propose(model_profile="glm-5.3", scenario="baseline", nodes=32)
        rejected = self.propose(model_profile="glm-5.3", scenario="baseline", nodes=40)
        harness.tick(submit=True)
        self.assertIn("32 nodes", self.state(large)["reason"])
        harness.decide(argparse.Namespace(command="approve", id=large, reason=None))
        harness.decide(argparse.Namespace(command="reject", id=rejected, reason="not now"))
        harness.tick(submit=True)
        self.assertEqual(self.state(large)["state"], "submitted")
        self.assertEqual(self.state(rejected)["state"], "rejected")

    def test_kernel_work_goes_to_an_interactive_session_and_is_never_submitted(self) -> None:
        kernel = self.propose(kind="kernel", by="user")
        harness.tick(submit=True)
        self.assertEqual(self.state(kernel)["state"], "kernel-work")
        with self.assertRaisesRegex(SystemExit, "not awaiting-approval"):
            harness.decide(argparse.Namespace(command="approve", id=kernel, reason=None))
        harness.tick(submit=True)
        self.assertEqual(self.state(kernel)["state"], "kernel-work")
        harness.close(argparse.Namespace(id=kernel, reason="patch merged; benchmark proposed as e0009"))
        self.assertEqual(self.state(kernel)["state"], "closed")

    def test_a_run_that_exists_is_not_run_again(self) -> None:
        experiment = self.propose()
        harness.tick(submit=False)
        key = self.state(experiment)["key"]
        with mock.patch.object(harness, "completed_runs", lambda: {key: "run-1"}):
            harness.tick(submit=True)
        self.assertEqual((self.state(experiment)["state"], self.state(experiment)["run_id"]), ("duplicate", "run-1"))

    def test_a_rerun_you_ask_for_is_not_a_duplicate(self) -> None:
        experiment = self.propose(rerun=True)
        harness.tick(submit=False)
        key = self.state(experiment)["key"]
        with mock.patch.object(harness, "completed_runs", lambda: {key: "run-1"}):
            harness.tick(submit=True)
        self.assertEqual(self.state(experiment)["state"], "submitted")
        self.assertTrue(self.state(experiment)["rerun"])

    def test_an_unknown_scenario_is_invalid(self) -> None:
        experiment = self.propose(scenario="no-such-layer")
        harness.tick(submit=True)
        self.assertEqual(self.state(experiment)["state"], "invalid")

    def test_finished_jobs_are_collected_and_retriable_failures_retried_once(self) -> None:
        done, flaky = self.propose(), self.propose(suite="benchmarks/pareto-decode.tsv")
        harness.tick(submit=True)
        jobs = {self.state(done)["job"]: {"status": "complete", "run_id": "r1", "validity": {"status": "ok"}}}
        error = {"error": {"type": "connection-reset", "retriable": True}}
        with mock.patch.object(harness, "run_of_job", jobs.get), mock.patch.object(harness, "job_event", lambda job: error):
            harness.tick(submit=True)
            self.assertEqual(self.state(done)["state"], "done")
            self.assertEqual((self.state(flaky)["state"], self.state(flaky)["job"]), ("submitted", "779"))
            harness.tick(submit=True)
        self.assertEqual(self.state(flaky)["state"], "failed")

    def test_a_time_limit_after_the_timed_points_is_not_retried(self) -> None:
        slow, hung = self.propose(), self.propose(suite="benchmarks/pareto-decode.tsv")
        harness.tick(submit=True)
        jobs = {self.state(slow)["job"]: {"status": "running", "stages": {"measurement_completed_at": "2026-12-06T19:28:28Z"}},
                self.state(hung)["job"]: {"status": "running", "stages": {}}}
        limit = {"error": {"type": "time-limit", "retriable": True}}
        with mock.patch.object(harness, "run_of_job", jobs.get), mock.patch.object(harness, "job_event", lambda job: limit):
            harness.tick(submit=False)
        self.assertEqual(self.state(slow)["state"], "failed")
        self.assertTrue(self.state(slow)["error"]["measurement_completed"])
        self.assertEqual(self.state(hung)["state"], "queued")  # stopped before its timed points finished: retried


class CancelTests(Base):
    def test_a_cancelled_experiment_is_never_submitted_or_analysed(self) -> None:
        experiment = self.propose()
        harness.cancel(argparse.Namespace(ids=[experiment], reason="not wanted"))
        self.assertEqual(self.state(experiment)["state"], "cancelled")
        with self.assertRaisesRegex(SystemExit, "not open"):
            harness.cancel(argparse.Namespace(ids=[experiment], reason="again"))


class UniformRoutingTests(Base):
    def test_only_random_token_suites_get_uniform_routing(self) -> None:
        suites = ROOT / "benchmarks"
        self.assertEqual(harness.with_uniform_routing("min-nodes-1", suites / "poisson-decode.tsv"), "min-nodes-1+routing-uniform")
        self.assertEqual(harness.with_uniform_routing("baseline", suites / "standard.tsv"), "routing-uniform")
        for real in ("chat.tsv", "agentic.tsv", "standard-mixed.tsv", "rl-coding.tsv", "routing.tsv"):
            self.assertEqual(harness.with_uniform_routing("min-nodes-1", suites / real), "min-nodes-1", real)
        self.assertEqual(harness.with_uniform_routing("x+routing-uniform", suites / "standard.tsv"), "x+routing-uniform")

    def test_eplb_is_judged_on_real_routing_not_on_random_tokens(self) -> None:
        # Random-token suites run with uniform simulated routing: perfectly balanced, so EPLB can only cost.
        record = {"id": "x", "model_profile": "chonk-fp8", "nodes": 1}
        refused = harness.check({**record, "scenario": "min-nodes-1+moe-triton+eplb+routing-uniform",
                                 "suite": "benchmarks/standard.tsv"}, {})
        self.assertEqual(refused[0], "invalid")
        self.assertIn("real-text suite", refused[1]["reason"])
        self.assertEqual(harness.check({**record, "scenario": "min-nodes-1+moe-triton+prefix-caching+eplb",
                                        "suite": "benchmarks/rl-coding.tsv"}, {})[0], "queued")

    def test_a_proposal_records_the_scenario_that_runs(self) -> None:
        self.assertEqual(self.state(self.propose())["scenario"], "min-nodes-1+moe-triton+routing-uniform")


class AdoptTests(Base):
    def test_a_complete_run_starts_a_line_as_a_done_experiment(self) -> None:
        run = harness.LEDGER.parent / "results" / "r9"
        run.mkdir(parents=True)
        (run / "manifest.json").write_text(json.dumps({
            "status": "complete", "run_id": "r9", "scenario": {"id": "tp1-pp4", "model_profile": "chonk-fp8"},
            "suite": {"path": "benchmarks/standard.tsv"}, "validity": {"status": "ok"}}))
        with mock.patch.object(harness, "RESULTS", run.parent), mock.patch.object(harness, "verdict", lambda r, t: "first"), \
                mock.patch("builtins.print"):
            harness.adopt(argparse.Namespace(run_id="r9", target="general", hypothesis="what limits it?"))
        record = harness.experiments()["e0001"]
        self.assertEqual((record["state"], record["run_id"], record["scenario"]), ("done", "r9", "tp1-pp4"))
        harness.tick(submit=True)  # an adopted run has no duplicate key; a tick must not trip on it
        self.assertEqual(harness.experiments()["e0001"]["state"], "done")


class LineageTests(Base):
    def test_the_lineage_walks_parent_runs_newest_first(self) -> None:
        first, second, third = self.propose(), self.propose(), self.propose()
        harness.append(first, "analyzed", run_id="r1", verdict="first run")
        harness.append(second, "analyzed", run_id="r2", parent="r1", verdict="moved the frontier", bottleneck="L")
        harness.append(third, "done", run_id="r3", parent="r2")
        lines = harness.lineage(self.state(third), harness.experiments())
        self.assertTrue(lines[0].startswith("r2 (experiment e0002)") and "moved the frontier" in lines[0])
        self.assertTrue(lines[1].startswith("r1 (experiment e0001)"))
        outside = self.propose(parent="r-old")
        self.assertEqual(harness.lineage(self.state(outside), harness.experiments()), ["r-old (outside this loop); notes: none"])


class SettingsTests(Base):
    def test_settings_change_the_rules_and_are_checked(self) -> None:
        harness.config_command(argparse.Namespace(key="max_loop_nodes", value="1"))
        with self.assertRaisesRegex(ValueError, "unknown setting"):
            loop_config.parse("min_gian=0.1")
        with self.assertRaisesRegex(ValueError, "must be like"):
            loop_config.parse("line_stop=two")
        experiment = self.propose(model_profile="glm-5.3", scenario="baseline", nodes=4)
        harness.tick(submit=True)
        self.assertEqual(self.state(experiment)["reason"], "4 nodes > 1")
        harness.config_command(argparse.Namespace(key="max_loop_nodes", value="24"))
        self.assertEqual(loop_config.changed(), {"max_loop_nodes": 24})  # a value you set stays, even at its default

    def test_instructions_reach_the_prompt_and_child_proposals(self) -> None:
        harness.instructions_file().write_text("<!-- example -->\nOptimize the 20-40 band.\n")
        told = harness.instructions({"instructions": "One node only."})
        self.assertIn("Optimize the 20-40 band.", told)
        self.assertIn("One node only.", told)
        self.assertNotIn("example", told)
        harness.instructions_file().unlink()
        self.assertTrue(harness.instructions({}).startswith("(none"))

    def test_the_loop_records_its_settings_and_stops_at_its_budget(self) -> None:
        experiment = self.propose()
        complete = {"status": "complete", "run_id": "r1"}
        with mock.patch("builtins.print"), mock.patch.object(harness.time, "sleep"), \
                mock.patch.object(harness, "run_of_job", lambda job: complete), \
                mock.patch.object(harness, "verdict", lambda run, target: "moved the frontier"), \
                mock.patch.object(harness, "analyze_run", lambda e: harness.append(e, "analyzed")):
            harness.loop(argparse.Namespace(set=["max_analyses=1", "interval_s=1"], detach=False))
        self.assertEqual(self.state(experiment)["state"], "analyzed")
        started, ended = [e for e in harness.events() if e["id"] == harness.LOOP]
        self.assertEqual((started["settings"]["max_analyses"], ended["reason"]), (1, "analysis budget reached (1)"))
        self.assertNotIn(harness.LOOP, harness.experiments())
        self.assertFalse(harness.loop_state()["running"])

    def test_at_its_budget_the_loop_still_analyses_its_own_runs_but_submits_nothing(self) -> None:
        backlog = self.propose()
        harness.tick(submit=True)  # a run left from an earlier loop
        harness.LEDGER.write_text(harness.LEDGER.read_text().replace('"at": "20', '"at": "19'))
        mine, unsent = self.propose(suite="benchmarks/pareto-decode.tsv"), None
        order: list[str] = []

        def analyze(experiment: str) -> None:
            nonlocal unsent
            order.append(experiment)
            harness.append(experiment, "analyzed")
            unsent = unsent or self.propose(suite="benchmarks/rl-coding.tsv")  # a proposal at the budget

        with mock.patch("builtins.print"), mock.patch.object(harness.time, "sleep"), \
                mock.patch.object(harness, "run_of_job", lambda job: {"status": "complete", "run_id": f"r{job}"}), \
                mock.patch.object(harness, "verdict", lambda run, target: "moved the frontier"), \
                mock.patch.object(harness, "analyze_run", analyze):
            harness.loop(argparse.Namespace(set=["max_analyses=1", "interval_s=1"], detach=False))
        self.assertEqual(order, [backlog, mine])
        self.assertEqual(self.state(unsent)["state"], "queued")
        self.assertEqual(harness.events()[-1]["reason"], "analysis budget reached (1)")

    def test_the_loops_own_finished_runs_are_analysed_before_older_ones(self) -> None:
        old, new = self.propose(), self.propose(suite="benchmarks/pareto-decode.tsv")
        for experiment, at in ((old, "2020-01-01T00:00:00Z"), (new, "2026-01-01T00:00:00Z")):
            harness.LEDGER.open("a").write(json.dumps({"at": at, "id": experiment, "event": "submitted", "job": "1"}) + "\n")
            harness.append(experiment, "done", run_id=f"r-{experiment}")
        order: list[str] = []
        with mock.patch("builtins.print"), mock.patch.object(harness, "analyze_run", order.append):
            harness.tick(False, True, since="2025-01-01T00:00:00Z", limit=1)
        self.assertEqual(order, [new])


class LoopLifeTests(Base):
    def test_a_signal_ends_the_loop_with_a_record(self) -> None:
        def killed(*args: object, **kwargs: object) -> None:
            raise harness.Stopped("SIGTERM")
        with mock.patch("builtins.print"), mock.patch.object(harness, "tick", killed), \
                mock.patch.object(harness.signal, "signal"):
            harness.loop(argparse.Namespace(set=None, detach=False))
        self.assertEqual(harness.events()[-1]["reason"], "stopped by signal SIGTERM")

    def test_detach_starts_a_user_unit_without_the_terminal_s_variables(self) -> None:
        calls: list[list[str]] = []
        env = {"HARNESS_DIR": "harness/x", "PATH": "/bin", "CLAUDECODE": "1", "REX_BLOCK": "b", "TERM": "xterm",
               "BASH_FUNC_ml%%": "() { :; }", "INVOCATION_ID": "abc"}
        with mock.patch.dict(harness.os.environ, env, clear=True), mock.patch("builtins.print"), \
                mock.patch.object(harness.shutil, "which", lambda name: "/usr/bin/" + name), \
                mock.patch.object(harness.subprocess, "run", lambda *a, **k: mock.Mock(returncode=3)), \
                mock.patch.object(harness, "run", calls.append):
            harness.loop(argparse.Namespace(set=None, detach=True))
        command = calls[0]
        self.assertEqual(command[:3], ["systemd-run", "--user", f"--unit=harness-loop-{harness.loop_config.PATH.parent.name}"])
        self.assertIn("--setenv=HARNESS_DIR", command)
        self.assertEqual([c for c in command if c.startswith("--setenv=")], ["--setenv=HARNESS_DIR", "--setenv=PATH"])
        self.assertIn(f"--property=StandardOutput=append:{(harness.loop_config.PATH.parent / 'loop.log').resolve()}", command)
        self.assertEqual(command[-1], "loop")
        self.assertEqual(harness.events(), [])  # the unit records its own start


class LineTests(Base):
    def line(self, name: str, *verdicts: str) -> str:
        parent = None
        for number, verdict in enumerate(verdicts):
            experiment = self.propose(parent=parent)
            harness.append(experiment, "analyzed", run_id=f"{name}{number}", parent=parent, frontier=verdict)
            parent = f"{name}{number}"
        return parent

    def test_an_agent_cannot_extend_a_line_after_two_runs_without_progress(self) -> None:
        stalled = self.line("a", "moved the frontier", "within noise", "diagnostic")
        moving = self.line("b", "within noise", "moved the frontier")
        refused, allowed, user = (self.propose(parent=stalled), self.propose(parent=moving),
                                  self.propose(parent=stalled, by="user"))
        harness.tick(submit=False)
        self.assertEqual(self.state(refused)["state"], "line-stopped")
        self.assertIn("e0003 (diagnostic), e0002 (within noise)", self.state(refused)["reason"])
        self.assertEqual([self.state(e)["state"] for e in (allowed, user)], ["queued", "queued"])

    def test_a_duplicate_does_not_take_the_place_of_the_run_it_repeats(self) -> None:
        moving = self.line("c", "within noise", "moved the frontier")
        harness.append(self.propose(parent=moving), "duplicate", run_id=moving)
        lineage = [e["id"] for _, e in harness.ancestors({"parent": moving}, harness.experiments())]
        self.assertEqual(lineage, ["e0002", "e0001"])


class KernelTests(Base):
    def kernel(self, **evidence: object) -> str:
        return self.propose(kind="kernel", by="opus-5.5", evidence={"bottleneck": "F", "floor_gap": 2.0,
                            "profiled_run": "run-p", "tried": ["e0001"], **evidence})

    def test_an_agent_kernel_proposal_needs_a_profile_room_and_tried_changes(self) -> None:
        tried = self.propose()
        harness.append(tried, "analyzed")
        with mock.patch.object(harness, "profiled", lambda run: run == "run-p"):
            unprofiled, small, untried, good = (self.kernel(profiled_run="run-x"), self.kernel(floor_gap=1.1),
                                                self.kernel(tried=[]), self.kernel())
            harness.tick(submit=True)
        self.assertIn("profiling run first", self.state(unprofiled)["reason"])
        self.assertIn("not enough room", self.state(small)["reason"])
        self.assertIn("tried in this loop", self.state(untried)["reason"])
        self.assertEqual(self.state(good)["state"], "kernel-work")

    def test_a_kernel_proposal_may_rerun_a_finished_scenario(self) -> None:
        class Everything(dict):
            def __contains__(self, key: object) -> bool:
                return True

            def __getitem__(self, key: object) -> str:
                return "run-done"
        record = self.state(self.propose(kind="kernel", by="user"))
        self.assertEqual(harness.check(record, Everything())[0], "kernel-work")
        self.assertEqual(harness.check(record | {"kind": "benchmark"}, Everything())[0], "duplicate")

    def test_open_writes_the_brief_starts_a_session_and_resumes_it(self) -> None:
        kernel = self.propose(kind="kernel", by="user")
        harness.tick(submit=True)
        commands = []
        with mock.patch.object(harness.os, "execvp", lambda name, command: commands.append(command)), \
                mock.patch.object(harness.os, "chdir"), mock.patch("builtins.print"), \
                mock.patch.dict(harness.os.environ, {"NOTES_ROOT": str(harness.LEDGER.parent / "notes")}):
            harness.open_session(argparse.Namespace(id=kernel, agent="opus-5.5", effort=None))
            harness.open_session(argparse.Namespace(id=kernel, agent="opus-5.5", effort=None))
        session = self.state(kernel)["session"]
        self.assertEqual(commands[0][commands[0].index("--session-id") + 1], session)
        self.assertEqual(commands[1], ["claude", "--resume", session])
        self.assertIn("Kernel work", Path(self.state(kernel)["brief"]).read_text())


LAYER = {"id": "test-layer", "description": "Triton MoE in the decode role.",
         "role_server": {"decode": {"moe-backend": "triton"}}}


class ScenarioBase(Base):
    def setUp(self) -> None:
        super().setUp()
        # A copy of config/ (links) with its own scenarios folder, so written layers stay out of the repository.
        root = self.temp
        scenarios = root / "config" / "scenarios"
        scenarios.mkdir(parents=True)
        for path in harness.scenario.SCENARIO_DIR.glob("*.json"):
            (scenarios / path.name).symlink_to(path)
        for name in ("platforms", "models"):
            (root / "config" / name).symlink_to(harness.scenario.ROOT / "config" / name)
        self.dir = scenarios
        patches = {"ROOT": root, "SCENARIO_DIR": scenarios, "PLATFORM_DIR": root / "config/platforms",
                   "MODEL_DIR": root / "config/models"}
        for name, value in patches.items():
            self.enterContext(mock.patch.object(harness.scenario, name, value))


class LayerTests(ScenarioBase):
    SCENARIO = "disaggregated-pd-pp4-decode-pp4+test-layer"

    def layer(self, layer: dict, scenario: str = SCENARIO) -> str:
        path = harness.LEDGER.parent / f"layer-{len(harness.experiments())}.json"
        path.write_text(json.dumps(layer))
        return self.propose(kind="layer", layer=str(path), scenario=scenario, model_profile="chonk-fp8")

    def test_a_settings_layer_is_written_and_run(self) -> None:
        experiment = self.layer(LAYER)
        harness.tick(submit=True)
        self.assertEqual((self.state(experiment)["state"], self.state(experiment)["nodes"]), ("submitted", 2))
        self.assertEqual(json.loads((self.dir / "test-layer.json").read_text()), LAYER)

    def test_the_same_layer_is_reused_and_another_with_its_id_refused(self) -> None:
        first = self.layer(LAYER)
        again = self.layer(LAYER, scenario=f"{self.SCENARIO}+mooncake-max-wr-2048")
        other = self.layer({**LAYER, "role_server": {"decode": {"moe-backend": "deep_gemm"}}},
                           scenario=f"{self.SCENARIO}+decode-seqs-1024")
        harness.tick(submit=False)
        self.assertEqual([self.state(e)["state"] for e in (first, again, other)], ["queued", "queued", "invalid"])
        self.assertIn("exists with other settings", self.state(other)["reason"])

    def test_layouts_and_layers_that_do_not_resolve_are_refused_and_not_left_behind(self) -> None:
        layout = self.layer({**LAYER, "topology": {"nodes": 2}})
        unused = self.layer(LAYER, scenario="disaggregated-pd-pp4-decode-pp4")
        no_role = self.layer(LAYER, scenario="min-nodes-1+test-layer")
        harness.tick(submit=False)
        self.assertIn("settings layers only", self.state(layout)["reason"])
        self.assertIn("does not use layer", self.state(unused)["reason"])
        self.assertIn("role_server", self.state(no_role)["reason"])
        self.assertFalse((self.dir / "test-layer.json").exists())


TUNED_NAME = "E=64,N=1920,device_name=NVIDIA_GH200_120GB,dtype=fp8_w8a8,block_shape=[128,128].json"


class TunedConfigLayerTests(ScenarioBase):
    SCENARIO = "disaggregated-pd-pp4-decode-pp4+moe-tuned-test"
    layer = LayerTests.layer

    def setUp(self) -> None:
        super().setUp()
        notes = self.temp / "notes"
        self.enterContext(mock.patch.dict("os.environ", {"NOTES_ROOT": str(notes)}))
        self.work = notes / "run-a" / "analysis" / "e0001" / "moe-tune" / "configs"
        self.work.mkdir(parents=True)

    def table(self, name: str = TUNED_NAME, folder: Path | None = None, rows: dict | None = None) -> str:
        path = (folder or self.work) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(tune_fused_moe.config_table(
            rows or {1: dict(zip(tune_fused_moe.CONFIG_KEYS, (16, 64, 128, 1, 4, 3), strict=True))}, "3.7.1")))
        return str(path)

    def tuned(self, files: list[str], scenario: str = SCENARIO) -> str:
        return self.layer({"id": "moe-tuned-test", "description": "Tuned decode MoE.", "files": files}, scenario)

    def test_tuned_configs_are_copied_and_vllm_pointed_at_them(self) -> None:
        source = self.table()
        experiment = self.tuned([source])
        harness.tick(submit=False)
        self.assertEqual(self.state(experiment)["state"], "queued")
        copied = self.dir.parent / "fused-moe" / "moe-tuned-test" / TUNED_NAME
        self.assertEqual(copied.read_bytes(), Path(source).read_bytes())
        stored = json.loads((self.dir / "moe-tuned-test.json").read_text())
        self.assertEqual(stored["environment"], {"VLLM_TUNED_CONFIG_FOLDER": "config/fused-moe/moe-tuned-test"})
        self.assertNotIn("files", stored)
        self.assertIn(harness.file_sha256(Path(source))[:12], stored["description"])

    def test_other_files_under_the_same_id_are_refused(self) -> None:
        first = self.tuned([self.table()])
        harness.tick(submit=False)
        other = self.tuned([self.table(folder=self.work.parent / "v2",
                                       rows={8: dict(zip(tune_fused_moe.CONFIG_KEYS, (32, 64, 128, 1, 4, 3), strict=True))})],
                           scenario=f"{self.SCENARIO}+mooncake-max-wr-2048")
        harness.tick(submit=False)
        self.assertEqual([self.state(e)["state"] for e in (first, other)], ["queued", "invalid"])
        self.assertIn("exists with other settings", self.state(other)["reason"])

    def test_files_outside_work_folders_or_not_config_tables_are_refused_and_not_left_behind(self) -> None:
        outside = self.tuned([self.table(folder=self.temp / "elsewhere")])
        renamed = self.tuned([self.table(name="moe.json")])
        bad = self.work / "bad" / TUNED_NAME
        bad.parent.mkdir()
        bad.write_text(json.dumps({"1": {"BLOCK_SIZE_M": 16}}))
        not_table = self.tuned([str(bad)])
        unresolved = self.tuned([self.table()], scenario="no-such-layout+moe-tuned-test")
        harness.tick(submit=False)
        self.assertIn("not a file in an analysis work folder", self.state(outside)["reason"])
        self.assertIn("not a fused_moe config name", self.state(renamed)["reason"])
        self.assertIn("not a fused_moe config table", self.state(not_table)["reason"])
        self.assertEqual(self.state(unresolved)["state"], "invalid")
        self.assertFalse((self.dir / "moe-tuned-test.json").exists())
        self.assertFalse((self.dir.parent / "fused-moe" / "moe-tuned-test").exists())


class SweepTests(ScenarioBase):
    PD = "disaggregated-pd-pp4-decode-pp4"

    def sweep(self, sweep: str, scenario: str = PD) -> list[str]:
        before = len(harness.experiments())
        self.propose(scenario=scenario, model_profile="chonk-fp8", sweep=sweep, parent="run-a",
                     suite="benchmarks/rl-coding.tsv")
        return [f"e{n:04d}" for n in range(before + 1, len(harness.experiments()) + 1)]

    def test_a_sweep_is_one_layer_run_per_value_with_the_same_parent(self) -> None:
        runs = self.sweep("decode.max-num-seqs=256,768")
        harness.tick(submit=False)
        self.assertEqual([self.state(e)["state"] for e in runs], ["queued", "queued"])
        self.assertEqual([self.state(e)["scenario"] for e in runs],
                         [f"{self.PD}+decode-max-num-seqs-256", f"{self.PD}+decode-max-num-seqs-768"])
        self.assertEqual({self.state(e)["parent"] for e in runs}, {"run-a"})
        # Above 512 the CUDA graph sizes follow, and a decode role's step budget follows its cap.
        written = json.loads((self.dir / "decode-max-num-seqs-768.json").read_text())["role_server"]["decode"]
        self.assertEqual(written, {"max-num-seqs": 768, "max-num-batched-tokens": 768,
                                   "compilation-config": {"max_cudagraph_capture_size": 768}})

    def test_a_value_replaces_an_earlier_sweep_layer_of_the_same_setting(self) -> None:
        [run] = self.sweep("decode.max-num-seqs=512", scenario=f"{self.PD}+decode-max-num-seqs-256")
        self.assertEqual(self.state(run)["scenario"], f"{self.PD}+decode-max-num-seqs-512")

    def test_values_that_cannot_take_effect_are_refused(self) -> None:
        server, low, many = (self.sweep("server.max-num-seqs=64")[0], self.sweep("prefill.max-num-batched-tokens=8")[0],
                             self.sweep("decode.max-num-seqs=1,2,3,4,5")[0])
        harness.tick(submit=False)
        self.assertIn("does not take effect", self.state(server)["reason"])
        self.assertIn("below max-num-seqs", self.state(low)["reason"])
        self.assertIn("1 to 4", self.state(many)["reason"])
        self.assertFalse((self.dir / "server-max-num-seqs-64.json").exists())


if __name__ == "__main__":
    unittest.main()

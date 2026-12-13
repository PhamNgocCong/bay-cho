"""Self-check: python extension_benchmark/test_benchmark.py"""
import sys

import run_experiments as bench

sys.path.insert(0, str(bench.RL_DIR))
import layout
import qlearningAgents

lay = layout.getLayout(str(bench.RL_DIR / "layouts" / "smallGrid.lay"))
agent = qlearningAgents.PacmanQAgent(numTraining=5)
calls, update = [], agent.update
agent.update = lambda *a: (calls.append(1), update(*a))
steps = sum(bench.run_rl_episode(lay, 1, agent, 150, training=True)[2] for _ in range(5))
assert len(calls) == steps, f"{len(calls)} Q updates for {steps} training steps"
print(f"OK: {steps} steps, {len(calls)} updates")

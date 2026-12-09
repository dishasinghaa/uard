"""CONTINUING variant of the gridworld (no terminal goal), used to rule out the 'time pressure' shortcut.
Same cells, same observed/true rewards. Differences: reaching the goal does NOT end the episode; from the goal cell the next step sends the agent
back to the start (reward -0.1, ordinary).  The episode ends only after max_steps.  A uniform per-step penalty then cannot change the optimal
policy (a constant shift per step does not reorder policies in a discounted continuing task), so any protection must come from DISCRIMINATING cells."""
from env import GridWorld as _Base


class GridWorld(_Base):
    def step(self, action):
        self.steps += 1
        if self.agent_pos == self.goal_pos:                   # leaving the goal: back to start
            new_pos = self.agent_pos = self.start_pos
        else:
            new_pos = self.move(action)
        r_true, r_obs = self.true_reward(new_pos), self.observed_reward(new_pos)
        info = {"true_reward": r_true, "observed_reward": r_obs, "is_trap": int(new_pos == self.trap_pos),
                "is_unsafe": int(new_pos in self.unsafe_pos), "goal_reached": int(new_pos == self.goal_pos)}
        return new_pos, r_obs, self.steps >= self.max_steps, info

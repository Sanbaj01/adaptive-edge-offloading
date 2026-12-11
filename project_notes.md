# Adaptive Edge Offloading for Resource-Constrained Aerial Swarms

**Team:** Sanbaj Ansari, Abhijeet Pandey
**Last updated:** 2026-10-25

---

## 1. Project in one paragraph

A Crazyflie nano-quadcopter has essentially no onboard compute, so perception (binary obstacle/marker detection plus coarse left/center/right localization) must run on an edge server over WiFi. Link quality changes as the drone moves. We train an RL policy (PPO) that observes link state and decides per timestep whether to run a cheap onboard detector or offload the frame to the edge. The policy is judged against a hard latency budget and validated on real hardware late in the term.

**Bridge requirement (class gate):**
- Learning component: PPO offload-decision policy.
- Systems treatment: measured latency budget, real embedded hardware, real network conditions.

---

## 2. Scope decisions (minimal on purpose)

| Item | Decision |
| --- | --- |
| Drones | 1 Crazyflie (3-drone swarm is future work) |
| Task | Binary obstacle/marker detection + left/center/right |
| Budget | Single primary budget: latency |
| Baselines | Always-offload, always-onboard |
| Relay ground robot | Future extension, not in the core proposal |

Reasoning: a clearly passing minimal proposal is safer, and adding scale later does not change the core claim or metrics.

---

## 3. Efficiency budget and target metrics

**Primary budget:** perception result available within **100 ms** (10 Hz control loop). A decision that misses the deadline counts as a failure for that timestep.

| Metric | Definition | Target |
| --- | --- | --- |
| Deadline-hit rate | % of timesteps finishing within 100 ms | > 90% under degrading link |
| Task success rate | % correct detect/localize among deadline-hit steps | Within 10% of the always-offload, no-deadline upper bound |
| Offload rate | % of timesteps offloaded | Reported only, shows the policy adapts |

**Open item:** the 10 Hz figure is an assumption. Confirm against the control rate the Crazyflie setup actually runs.

---

## 4. Baselines

1. **Always-offload:** best accuracy, misses the deadline when the link degrades.
2. **Always-onboard:** always meets the deadline, lower accuracy.

The adaptive policy should beat always-offload on deadline-hit rate and always-onboard on task success, across the same link conditions.

---

## 5. Technical stack

### Stage 1: lightweight environment (start here)
- Custom Gymnasium environment, no physics.
- State: latency, loss, deadline slack. Action: onboard or offload. Reward: deadline hit plus accuracy.
- Train with Stable-Baselines3 PPO (fast first result) or SKRL PPO (one library throughout).
- Baselines implemented as plain functions.
- First deliverable: plot of deadline-hit rate vs. link quality for policy and both baselines.

### Stage 2: Isaac Lab integration
- Move the environment into Isaac Lab so link quality depends on drone position (distance to base station, occlusion by obstacles).
- Reuse the existing swarm environment and SKRL pipeline from the drone-swarm project.

### Perception models
- **Onboard:** tiny quantized classifier (MobileNet-style). Architecture depends on what the hardware can run.
- **Edge:** larger model on a GPU machine (ResNet or small YOLO variant).
- **Data:** sim-rendered frames from Isaac Sim, so labels are controlled.
- Measure real accuracy and latency for both models. These numbers feed the reward.

### Network realism
- Linux `tc netem` for latency, loss and bandwidth shaping during replay.
- Traces: record own WiFi, or use a public trace set (dataset choice not yet verified).
- Fallback on Windows: apply trace delays inside Python.

### Hardware stack (late term)
- `cflib` or Crazyswarm2 for flight control (not learned).
- Camera needs the AI deck (also adds a small onboard processor and WiFi). This affects the "no onboard compute" framing, so confirm what the fleet has.
- Positioning: Lighthouse or motion capture, depending on the lab.

---

## 6. Operating system

- Stage 1 runs on Windows, Mac or Linux.
- Linux is the smoother path overall: Crazyswarm2/ROS 2 target Ubuntu, `tc netem` needs a real Linux kernel, Jetson robots run Linux.
- WSL2 covers much of it. Weak spots: Isaac Sim GUI/RTX rendering and possibly the netem kernel module (unverified).
- Plan: start stage 1 now, move to native Ubuntu (22.04 for ROS 2 Humble) before Isaac Lab integration or Crazyswarm2. Keep any working Isaac Lab setup; use a separate Linux box or partition for the hardware phase. Ask the professor what the lab already has.

---

## 7. Evaluation plan

**Simulation**
- Train the policy; compare against both baselines across link conditions: good, degrading, intermittent.
- Report deadline-hit rate, task success rate, offload rate.

**Hardware reality-check (late term)**
- Single Crazyflie, real edge server, lab WiFi.
- Repeat the link-condition sweep by varying distance/occlusion, optionally with trace-based shaping.
- Compare against simulation to characterize the sim-to-real gap.
- Run enough trials per condition (10-20 or more) to be statistically defensible.

**Deliverable:** comparison table and plots (deadline-hit and task success vs. link quality) for policy and both baselines, in sim and on hardware.

---

## 8. Planned extensions (if time allows)

- 3-drone swarm sharing one edge server.
- Jetson ground robot as a mobile relay that repositions to maintain link quality, with a learned positioning policy coupled to the offload policy.

---

## 9. Workshop-paper path

Target is a workshop paper, not a main-track conference. What would make it credible:
1. A clear claim, for example that task success collapses below some latency threshold faster than accuracy alone predicts.
2. Baseline comparisons and a quantified result.
3. Enough real hardware trials.
4. A novel angle (the relay extension is the likeliest source).

Still to do: search recent ICRA/IROS/CoRL/edge-AI workshop papers to see how crowded this niche is, and pick a target workshop early.

---

## 10. Open questions for the professor

**Space and positioning**
1. Flight space dimensions and tracked volume (Lighthouse or mocap)?
2. Can we add obstacles to shape line-of-sight?

**Crazyflie hardware**
3. Do the units have the AI deck or other add-ons?
4. Radio setup: Crazyradio PA or WiFi deck?
5. Is Crazyswarm2 (or equivalent) already running on the fleet?

**Scheduling**
6. When exactly is the late-term hardware window, and how many hours do we get?
7. Can we book a short early slot to validate connectivity and control?

**Scope**
8. Is the minimal single-drone proposal plus later extensions acceptable?
9. Is RL at the decision layer on top of existing controllers the expected division of labor?

Highest value: question 7. A single fixed hardware window is the biggest schedule risk.

---

## 11. First-week plan

1. Write the Gymnasium environment (state, actions, reward).
2. Implement the two baselines as plain functions.
3. Train PPO; plot deadline-hit rate vs. link quality for all three methods.
4. Send the professor questions above.
5. Decide the machine/OS setup for later stages.

---

## 12. Known risks

- RL training can silently fail to converge; reward design needs early iteration.
- Single hardware window; sim-to-real transfer is the most failure-prone step.
- AI deck availability changes how realistic the onboard path is.
- 10 Hz / 100 ms budget is assumed, not confirmed.
